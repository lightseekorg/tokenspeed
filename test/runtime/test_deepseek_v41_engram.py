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

"""Small Engram correctness checks; never allocate checkpoint-sized tables.

Optional local reference parity: set DEEPSEEK_V41_REFERENCE_DIR to a snapshot
containing config.json, tokenizer.json and inference/{engram,model}.py.
Four-device collective check: torchrun --standalone --nproc_per_node=4 -m pytest
    test/runtime/test_deepseek_v41_engram.py -k distributed_four_way
Rerun it with -k torchrun_ranks_share for a host-NUMA cuMem table the ranks
share through FABRIC handles.
Use CUDA_VISIBLE_DEVICES to select only free GPUs.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import ctypes
import gc
import importlib.util
import itertools
import json
import logging
import mmap
import os
import sys
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tokenspeed_kernel import host_memory

from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config, Mxfp8Config
from tokenspeed.runtime.models import deepseek_v41 as v41
from tokenspeed.runtime.models import deepseek_v41_engram as engram
from tokenspeed.runtime.models.deepseek_v41 import v41_mxfp8_config
from tokenspeed.runtime.models.deepseek_v41_engram import (
    DeepseekV41Engram,
    EngramHashState,
    EngramHostAlloc,
    EngramLayout,
    RowShardedEngramEmbedding,
    build_compressed_token_map,
    compute_hash_multipliers,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu", exclusive_group="process-groups")


@pytest.fixture(autouse=True)
def _finalize_dropped_host_tables():
    """Unregister the previous tests' host tables before a test starts.

    A collected host table calls cudaHostUnregister, which CUDA rejects on a
    capturing stream. If the collector ran inside ``torch.cuda.graph``, that
    error would invalidate the capture.
    """
    gc.collect()


def build_engram_previous_tokens(
    token_histories: Sequence[Sequence[int]],
    request_indices: Sequence[int],
    positions: Sequence[int],
) -> torch.Tensor:
    """Test oracle: CPU int64 [tokens, 3] raw lookbacks, newest first.

    Histories are physical-position request histories with nonparticipating
    positions marked -1; request indices and positions describe each packed
    token, as the runtime's fused preparation resolves them.
    """
    if len(request_indices) != len(positions):
        raise ValueError("Engram request indices and positions must have equal lengths")
    windows = []
    for request_index, position in zip(request_indices, positions, strict=True):
        if not 0 <= request_index < len(token_histories):
            raise ValueError(f"Invalid Engram history request index {request_index}")
        history = token_histories[request_index]
        if not 0 <= position <= len(history):
            raise ValueError(
                f"Engram history is missing tokens before position {position}"
            )
        window = [
            history[position - shift] if position >= shift else -1
            for shift in (1, 2, 3)
        ]
        if any(token_id < -1 for token_id in window):
            raise ValueError("Mark nonparticipating history tokens with -1")
        windows.append(window)
    return torch.tensor(windows, dtype=torch.int64, device="cpu").reshape(-1, 3)


class _Tokenizer:
    texts = [
        "<bos>",
        "<eos>",
        "<pad>",
        " The",
        "the",
        "THE",
        "café",
        "CAFE",
        "\t",
        " ",
        "",
        "\ufffd",
        "\ufffd",
    ]

    def __init__(self):
        self.backend_tokenizer = self

    def __len__(self):
        return len(self.texts)

    def decode(self, ids, skip_special_tokens):
        assert not skip_special_tokens
        return self.texts[ids[0]]

    def id_to_token(self, token_id):
        return f"raw_byte_{token_id}"


def _config():
    return SimpleNamespace(
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[72, 204],
        engram_max_ngram_size=4,
        engram_vocab_size=5,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=9,
        hc_mult=4,
        hidden_size=32,
        rms_norm_eps=1e-20,
    )


def _mapping(rank, tp_size, world_size):
    return Mapping(
        rank=rank,
        world_size=world_size,
        attn_tp_size=tp_size,
        attn_dp_size=world_size // tp_size,
        dense_tp_size=world_size,
        dense_dp_size=1,
        moe_tp_size=1,
        moe_ep_size=world_size,
        moe_dp_size=1,
        vision_tp_size=tp_size,
        vision_dp_size=1,
        linear_attn_tp_size=tp_size,
        pp_size=1,
        pp_layer_partition=None,
        nprocs_per_node=world_size,
        nnodes=1,
        base_gpu_id=0,
        gpu_id_step=1,
    )


# Host tables in a registered mmap, as before host-NUMA cuMem memory existed.
_SHARED_MMAP = EngramHostAlloc("shared", "mmap", "writer")
_SHARDED_MMAP = EngramHostAlloc("sharded", "mmap", "writer")


@contextlib.contextmanager
def _graph_capture(
    graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream | None = None
):
    """Collect first, so no finalizer (cudaHostUnregister) runs mid-capture."""
    gc.collect()
    with torch.cuda.graph(graph, stream=stream):
        yield


def _weights(rows, width):
    codes = ((torch.arange(rows * width).reshape(rows, width) % 17 - 8) / 4).to(
        torch.float8_e4m3fn
    )
    scales = (
        torch.arange(rows * (width // 32)).reshape(rows, width // 32) % 5 + 125
    ).to(torch.uint8)
    return codes, scales


def _dequant(codes, scales):
    return (
        (
            codes.float().unflatten(-1, (-1, 32))
            * scales.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
        )
        .flatten(-2)
        .to(torch.bfloat16)
    )


def _reference_hashes(state, histories, requests, positions):
    token_map = state.token_map.tolist()
    multipliers = state.multipliers.tolist()
    result = []
    for request, position in zip(requests, positions, strict=True):
        tokens, blocked = [], False
        for shift in range(4):
            source = histories[request][position - shift] if position >= shift else -1
            blocked |= source == -1
            tokens.append(state.pad_id if blocked else token_map[source])
        layers = []
        for primes, mult in zip(state.layout.primes, multipliers, strict=True):
            rolling, offset, ids = tokens[0] * mult[0], 0, []
            for shift, heads in enumerate(primes, start=1):
                rolling ^= tokens[shift] * mult[shift]
                for prime in heads:
                    ids.append(rolling % prime + offset)
                    offset += prime
            layers.append(ids)
        result.append(layers)
    return torch.tensor(result, dtype=torch.int64)


def test_token_compression_and_layout():
    assert build_compressed_token_map(_Tokenizer()) == (
        [0, 1, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8],
        9,
    )
    layout = EngramLayout.from_config(_config())
    assert layout.primes == (
        ((5, 7), (11, 13), (17, 19)),
        ((23, 29), (31, 37), (41, 43)),
    )
    config = _config()
    config.engram_vocab_size = 16_000_000
    config.engram_n_heads = 8
    config.engram_head_dim = 256
    config.engram_num_embeddings = [384006168, 384016682]
    real_layout = EngramLayout.from_config(config)
    assert real_layout.num_embeddings == (384006168, 384016682)
    multipliers = compute_hash_multipliers((1, 14), 4, 99092)
    assert torch.all(multipliers % 2 == 1)
    assert torch.all(multipliers * 99091 > 0)
    config.engram_num_embeddings[1] -= 1
    with pytest.raises(ValueError, match="prime buckets"):
        EngramLayout.from_config(config)
    config = _config()
    config.engram_compressed_vocab_size = 10
    with pytest.raises(ValueError, match="compressed vocabulary"):
        EngramHashState(config, _Tokenizer(), "cpu")


def test_history_chunk_prefix_reorder_and_speculative_rollback():
    state = EngramHashState(_config(), _Tokenizer(), "cpu")
    # -1 is a physical-position barrier, not a token to remove from the history.
    histories = [[3, 6, 7, -1, -1, 4, 5, 1], [1, 11, 12, 3, 4, 6]]
    original = [list(history) for history in histories]
    requests = [0] * 8 + [1] * 6
    positions = list(range(8)) + list(range(6))
    ids = torch.tensor(
        [histories[r][p] for r, p in zip(requests, positions, strict=True)]
    )
    mask = ids != -1
    previous = build_engram_previous_tokens(histories, requests, positions)
    full = state(ids, previous, mask)
    torch.testing.assert_close(
        full, _reference_hashes(state, histories, requests, positions), rtol=0, atol=0
    )
    for order in ([7, 10, 5, 6], [4, 5, 6, 7], [11, 12, 13], [3]):
        reqs, pos = [requests[i] for i in order], [positions[i] for i in order]
        actual = state(
            ids[order], build_engram_previous_tokens(histories, reqs, pos), mask[order]
        )
        torch.testing.assert_close(actual, full[order], rtol=0, atol=0)
    proposed = [histories[0][:6] + [6, 7, 8]]
    _ = state(
        torch.tensor(proposed[0][6:]),
        build_engram_previous_tokens(proposed, [0, 0, 0], [6, 7, 8]),
        torch.ones(3, dtype=torch.bool),
    )
    # Reject two proposed tokens and replay the accepted history: nothing to reset.
    torch.testing.assert_close(
        state(ids[:8], previous[:8], mask[:8]), full[:8], rtol=0, atol=0
    )
    assert histories == original
    assert set(dict(state.named_buffers())) == {
        "token_map",
        "primes",
        "reciprocals",
        "offsets",
        "multipliers",
    }
    assert not state.state_dict()
    assert build_engram_previous_tokens([], [], []).shape == (0, 3)
    with pytest.raises(ValueError, match="missing tokens"):
        build_engram_previous_tokens([[3]], [0], [2])
    with pytest.raises(ValueError, match="equal lengths"):
        build_engram_previous_tokens(histories, [0], [])
    # Mask the out-of-vocab current image placeholder before the token map gather.
    torch.testing.assert_close(
        state(torch.tensor([999999]), torch.tensor([[3, 4, 5]]), torch.tensor([False])),
        state(torch.tensor([-1]), torch.tensor([[3, 4, 5]]), torch.tensor([False])),
    )


def test_bounded_shard_loading_and_four_way_lookup(tmp_path, monkeypatch):
    rows, width = 19, 64
    codes, scales = _weights(rows, width)
    path = tmp_path / "table.safetensors"
    save_file(
        {"weight": codes, "scale": scales.view(torch.float8_e8m0fnu)},
        str(path),
        metadata=None,
    )
    calls = []

    def reduce_local(tensor, group, backend, op):
        assert group == (4, 5, 6, 7)  # not WORLD or the other attention DP replica
        assert backend is None and op == torch.distributed.ReduceOp.SUM
        # One row per token: [rows, columns * head_dim] keeps a decode batch
        # inside the workspace all-reduce's row window.
        assert tensor.shape == (1, 10 * width)
        return tensor

    monkeypatch.setattr(engram, "all_reduce", reduce_local)
    indices = torch.tensor([[0, 4, 5, 9, 10, 14, 15, 18, -1, 19]])
    outputs = []
    for rank in range(4, 8):
        embed = RowShardedEngramEmbedding(
            rows, width, _mapping(rank, 4, 8), "cpu", None, 1
        )
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in ("weight", "scale"):
                source = handle.get_slice(name)

                class TrackedSlice:
                    def get_shape(self):
                        return source.get_shape()

                    def __getitem__(self, key):
                        start, end = key[0].start, key[0].stop
                        assert embed.row_start <= start < end <= embed.row_end
                        assert end - start <= 2
                        calls.append((name, start, end))
                        return source[key]

                embed.load_sharded(name, TrackedSlice(), 2)
        assert embed.weight.dtype == torch.float8_e4m3fn
        assert embed.scale.dtype == torch.uint8
        assert embed.weight.numel() + embed.scale.numel() == 5 * (64 + 2)
        assert embed.weight.engram_row_sharded
        outputs.append(embed(indices, query_shard=None))
        valid_rows = embed.row_end - embed.row_start
        torch.testing.assert_close(
            embed.weight[:valid_rows].view(torch.uint8),
            codes[embed.row_start : embed.row_end].view(torch.uint8),
        )
        if rank == 7:
            assert torch.all(embed.weight[-1].view(torch.uint8) == 0)
            assert torch.all(embed.scale[-1] == 127)
    expected = _dequant(codes, scales)[indices.clamp(0, rows - 1)]
    expected[indices < 0] = 0
    expected[indices >= rows] = 0
    torch.testing.assert_close(torch.stack(outputs).sum(0), expected, rtol=0, atol=0)
    assert len(calls) == 22


def test_scale_bytes_and_loader_validation():
    embed = RowShardedEngramEmbedding(8, 256, _mapping(0, 1, 1), "cpu", None, 1)
    codes = torch.ones(8, 256).to(torch.float8_e4m3fn)
    # Includes E8M0 subnormal, extreme finite and NaN encodings.
    scales = torch.arange(256, dtype=torch.uint8).reshape(8, 32)[:, :8].contiguous()
    scales[0] = torch.tensor([0, 1, 125, 126, 127, 128, 254, 255], dtype=torch.uint8)
    embed.weight_loader(embed.weight, codes)
    embed.weight_loader(embed.scale, scales.view(torch.float8_e8m0fnu))
    torch.testing.assert_close(
        embed(torch.arange(8), query_shard=None),
        _dequant(codes, scales),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    with pytest.raises(TypeError, match="must stay FP8"):
        embed.weight_loader(embed.weight, codes.float())
    with pytest.raises(TypeError, match="exponent bytes"):
        embed.weight_loader(embed.scale, scales.float())
    with pytest.raises(ValueError, match="row width"):
        embed.weight_loader(embed.weight, codes[:, :32])


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires a GPU"
            ),
        ),
    ],
)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_embedding_noncontiguous_ids(device, ndim):
    embed = RowShardedEngramEmbedding(64, 256, _mapping(0, 1, 1), device, None, 1)
    codes = torch.randn(64, 256, device=device).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 132, (64, 8), dtype=torch.uint8, device=device)
    embed.weight_loader(embed.weight, codes)
    embed.weight_loader(embed.scale, scales)
    storage = torch.arange(96, device=device, dtype=torch.int64) % 70
    if ndim == 1:
        ids = storage[::2]
    elif ndim == 2:
        ids = storage.reshape(2, 2, 24)[:, 1]
    else:
        ids = storage.reshape(2, 4, 12).transpose(0, 1)
    assert not ids.is_contiguous()
    expected = _dequant(codes, scales)[ids.clamp(0, 63)]
    expected[ids >= 64] = 0
    torch.testing.assert_close(embed(ids, query_shard=None), expected, rtol=0, atol=0)


def _model(device, quant_config):
    return DeepseekV41Engram(
        _config(),
        1,
        _mapping(0, 1, 1),
        v41_mxfp8_config(quant_config),
        "model.layers.1.engram",
        device,
        None,
    )


def test_engram_reduce_lane_is_one_row_per_token():
    """The embedding reduces [tokens, n_hash_cols * head_dim] across attention
    TP; the lane armed for it is that width (V4.1-Flash: 24 * 256 = 6144),
    not head_dim with n_hash_cols folded into the rows, which would overflow
    the one-shot row window on every decode batch."""
    layout = engram.EngramLayout.from_config(_config())
    assert engram.engram_reduce_lane_width(layout) == (
        (layout.max_ngram_size - 1) * layout.n_heads * layout.head_dim
    )


def test_gate_matches_reference_and_mask_is_identity():
    torch.manual_seed(41)
    model = _model("cpu", None)
    codes, scales = _weights(72, 32)
    model.embed.weight_loader(model.embed.weight, codes)
    model.embed.weight_loader(model.embed.scale, scales)
    model.wkv.weight.data.copy_(torch.randn(160, 192) * 0.03)
    model.q_weight.data.copy_(torch.randn(4, 32))
    model.k_weight.data.copy_(torch.randn(4, 32))
    ids = torch.randint(72, (2, 3, 6))
    hidden = torch.randn(2, 3, 4, 32, dtype=torch.bfloat16)
    mask = torch.tensor([[True, True, False], [True, False, True]])
    kv = F.linear(_dequant(codes, scales)[ids].flatten(-2), model.wkv.weight)
    key, value = kv[..., :128].float().reshape(2, 3, 4, 32), kv[..., 128:].float()
    h = hidden.float()
    qnorm = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-20)
    knorm = key * torch.rsqrt(key.square().mean(-1, keepdim=True) + 1e-20)
    dot = (qnorm * model.q_weight.float() * knorm * model.k_weight.float()).sum(
        -1
    ) / 32**0.5
    assert torch.any(dot < 0) and torch.any(dot > 0)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    gate[~mask] = 0
    expected = (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(hidden.dtype)
    torch.testing.assert_close(
        model(hidden, ids, mask, query_shard=None), expected, rtol=0, atol=0
    )
    torch.testing.assert_close(
        model(hidden, ids, mask, query_shard=None)[~mask], hidden[~mask], rtol=0, atol=0
    )
    # Signed sqrt clamps zero to +sqrt(1e-6), rather than using sign(0) == 0.
    model.q_weight.data.zero_()
    expected = (h + torch.sigmoid(torch.tensor(0.001)) * value.unsqueeze(-2)).to(
        hidden.dtype
    )
    torch.testing.assert_close(
        model(hidden, ids, torch.ones_like(mask), query_shard=None),
        expected,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("config_class", [Fp8Config, Mxfp8Config])
@pytest.mark.parametrize("hopper", [False, True])
def test_quantized_projection_loader_aliases_and_real_table_metadata(
    monkeypatch, config_class, hopper
):
    monkeypatch.setattr(
        v41, "current_platform", lambda: SimpleNamespace(is_hopper=hopper)
    )
    quant = config_class.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
        }
    )
    model = _model("cpu", quant)
    assert isinstance(model.wkv.quant_method, v41._ReferenceFp8LinearMethod)
    assert model.wkv.weight.dtype == (torch.bfloat16 if hopper else torch.float8_e4m3fn)
    scale = torch.arange(30, dtype=torch.uint8).reshape(5, 6) % 4 + 125
    model.wkv.weight_scale_inv.weight_loader(
        model.wkv.weight_scale_inv, scale.view(torch.float8_e8m0fnu)
    )
    assert model.wkv.weight_scale_inv.dtype == torch.uint8
    assert model.wkv.quant_config.weight_block_size == [1, 32]
    assert quant.weight_block_size == [32, 32]
    expected = scale.repeat_interleave(32, dim=0)
    torch.testing.assert_close(model.wkv.weight_scale_inv, expected, rtol=0, atol=0)
    aliases = model.checkpoint_weight_aliases()
    assert aliases["layers.1.engram.embed.scale"] == "model.layers.1.engram.embed.scale"
    assert (
        aliases["layers.1.engram.wkv.scale"]
        == "model.layers.1.engram.wkv.weight_scale_inv"
    )
    assert {
        name.removeprefix("model.layers.1.engram.") for name in aliases.values()
    } == set(dict(model.named_parameters()))
    for rank in range(4):
        large = RowShardedEngramEmbedding(
            384016682, 256, _mapping(rank, 4, 4), "meta", None, 1
        )
        assert large.weight.shape == (96004171, 256)
        assert large.scale.shape == (96004171, 8)
        assert large.weight.element_size() == large.scale.element_size() == 1
        assert large.row_end <= 384016682


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_lookup_hash_and_graph_replay():
    state = EngramHashState(_config(), _Tokenizer(), "cuda:0")
    embed = RowShardedEngramEmbedding(72, 32, _mapping(0, 1, 1), "cuda:0", None, 1)
    codes, scales = _weights(72, 32)
    embed.weight_loader(embed.weight, codes)
    embed.weight_loader(embed.scale, scales)
    ids = torch.tensor([3, 4, 5], device="cuda:0")
    previous = torch.tensor([[-1, -1, -1], [3, -1, -1], [4, 3, -1]], device="cuda:0")
    mask = torch.ones(3, dtype=torch.bool, device="cuda:0")
    for _ in range(3):
        expected = embed(state(ids, previous, mask)[:, 0], query_shard=None)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with _graph_capture(graph):
        actual = embed(state(ids, previous, mask)[:, 0], query_shard=None)
    previous.copy_(torch.tensor([[6, 7, 8], [6, -1, 9], [11, 12, 1]], device="cuda:0"))
    mask[1] = False
    graph.replay()
    expected = embed(state(ids, previous, mask)[:, 0], query_shard=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_quantized_projection_forward():
    torch.manual_seed(41)
    quant = Mxfp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
        }
    )
    model = _model("cuda:0", quant)
    codes, scales = _weights(72, 32)
    model.embed.weight_loader(model.embed.weight, codes)
    model.embed.weight_loader(model.embed.scale, scales)
    # Power-of-two scales and exactly representable activations isolate W8A8 dispatch.
    weight, _ = _weights(160, 192)
    model.wkv.weight.weight_loader(
        model.wkv.weight, weight, shard_id=None, begin_size=None
    )
    scale = torch.full((5, 6), 121, dtype=torch.uint8)
    model.wkv.weight_scale_inv.weight_loader(model.wkv.weight_scale_inv, scale)
    model.wkv.quant_method.process_weights_after_loading(model.wkv)
    ids = torch.arange(24, device="cuda:0").reshape(4, 6)
    hidden = torch.randn(4, 4, 32, dtype=torch.bfloat16, device="cuda:0")
    mask = torch.ones(4, dtype=torch.bool, device="cuda:0")
    actual = model(hidden, ids, mask, query_shard=None)
    reference = _model("cuda:0", None)
    reference.embed.weight_loader(reference.embed.weight, codes)
    reference.embed.weight_loader(reference.embed.scale, scales)
    reference.wkv.weight.data.copy_((weight.float() / 64).to(torch.bfloat16))
    expected = reference(hidden, ids, mask, query_shard=None)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    # Hopper uses BF16 projection weights; other supported GPUs retain FP8.
    expected_dtype = (
        torch.bfloat16 if v41.current_platform().is_hopper else torch.float8_e4m3fn
    )
    assert model.wkv.weight.dtype == expected_dtype
    for _ in range(2):
        model(hidden, ids, mask, query_shard=None)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with _graph_capture(graph):
        captured = model(hidden, ids, mask, query_shard=None)
    hidden.mul_(0.5)
    mask[1] = False
    graph.replay()
    torch.testing.assert_close(
        captured, model(hidden, ids, mask, query_shard=None), rtol=0, atol=0
    )
    empty = model(hidden[:0], ids[:0], mask[:0], query_shard=None)
    assert empty.shape == (0, 4, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_engram_mhc_post_strided_fallback_matches_reference():
    """Verify strided mhc_post inputs on CUDA fallback match unfused gate."""
    torch.manual_seed(43)
    model = _model("cuda:0", None)
    codes, scales = _weights(72, 32)
    model.embed.weight_loader(model.embed.weight, codes)
    model.embed.weight_loader(model.embed.scale, scales)
    model.wkv.weight.data.copy_(
        (torch.randn(160, 192, device="cuda:0") * 0.03).bfloat16()
    )
    model.q_weight.data.copy_(torch.randn(4, 32, device="cuda:0").bfloat16())
    model.k_weight.data.copy_(torch.randn(4, 32, device="cuda:0").bfloat16())

    tokens = 6
    ids = torch.randint(72, (tokens, 6), device="cuda:0")
    mask = torch.tensor(
        [True, False, True, True, False, True], dtype=torch.bool, device="cuda:0"
    )
    x_wide = torch.randn(tokens, 64, dtype=torch.bfloat16, device="cuda:0")
    hidden_wide = torch.randn(tokens, 4, 64, dtype=torch.bfloat16, device="cuda:0")
    post_wide = torch.randn(tokens, 8, dtype=torch.float32, device="cuda:0")
    comb_wide = torch.randn(tokens, 4, 8, dtype=torch.float32, device="cuda:0")

    x_sliced = x_wide[:, ::2]
    hidden_sliced = hidden_wide[:, :, ::2]
    post_sliced = post_wide[:, ::2]
    comb_sliced = comb_wide[:, :, ::2]
    assert not post_sliced.is_contiguous()

    unfused_post = (
        post_sliced.unsqueeze(-1) * x_sliced.float().unsqueeze(1)
        + torch.einsum("tik,tih->tkh", comb_sliced, hidden_sliced.float())
    ).to(torch.bfloat16)
    expected = model(unfused_post, ids, mask, query_shard=None)

    # Strided post_mix alone skips fusion and exercises the mhc_post fallback.
    actual_post_only = model(
        hidden_sliced.contiguous(),
        ids,
        mask,
        query_shard=None,
        mhc_post=(x_sliced.contiguous(), post_sliced, comb_sliced.contiguous()),
    )
    torch.testing.assert_close(actual_post_only, expected, rtol=2**-6, atol=2e-3)

    actual_all_strided = model(
        hidden_sliced,
        ids,
        mask,
        query_shard=None,
        mhc_post=(x_sliced, post_sliced, comb_sliced),
    )
    torch.testing.assert_close(actual_all_strided, expected, rtol=2**-6, atol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("alloc", ["mmap", "cumem"])
def test_cuda_host_table_feeds_wkv_its_mxfp8_rows(alloc):
    """A shared host table hands wkv quantized rows; the output is the GPU
    table's BF16 round trip bit for bit, eagerly and replayed, whether the
    table is a registered mmap or 2 MiB-page host-NUMA memory."""
    if alloc == "cumem" and host_memory.probe_host_memory(0, False):
        pytest.skip(host_memory.probe_host_memory(0, False))
    quant = Mxfp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
        }
    )
    torch.manual_seed(7)
    codes, scales = _weights(72, 32)
    weight = (torch.randn(160, 192) * 4).to(torch.float8_e4m3fn)
    models = []
    for host_table in (False, True):
        model = DeepseekV41Engram(
            _config(),
            1,
            _mapping(0, 1, 1),
            v41_mxfp8_config(quant),
            "model.layers.1.engram",
            "cuda:0",
            EngramHostAlloc("shared", alloc, "writer") if host_table else None,
        )
        model.embed.weight_loader(model.embed.weight, codes)
        model.embed.weight_loader(model.embed.scale, scales)
        model.wkv.weight.weight_loader(
            model.wkv.weight, weight, shard_id=None, begin_size=None
        )
        model.wkv.weight_scale_inv.weight_loader(
            model.wkv.weight_scale_inv, torch.full((5, 6), 121, dtype=torch.uint8)
        )
        model.wkv.quant_method.process_weights_after_loading(model.wkv)
        models.append(model)
    gpu, host = models
    assert host.embed.has_full_packed_table and not gpu.embed.has_full_packed_table
    assert (host.embed.cumem is not None) == (alloc == "cumem")
    hashes = torch.randint(0, 72, (5, 2, 6), device="cuda:0")
    hashes[1, 0, 2], hashes[3, 0, 5] = -1, 72
    ids = hashes[:, 0]
    hidden = torch.randn(5, 4, 32, dtype=torch.bfloat16, device="cuda:0")
    mask = torch.tensor([True, True, False, True, True], device="cuda:0")
    torch.testing.assert_close(
        host(hidden, ids, mask, query_shard=None),
        gpu(hidden, ids, mask, query_shard=None),
        rtol=0,
        atol=0,
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with _graph_capture(graph):
        captured = host(hidden, ids, mask, query_shard=None)
    hashes.copy_(torch.randint(0, 72, (5, 2, 6), device="cuda:0"))
    graph.replay()
    torch.testing.assert_close(
        captured, gpu(hidden, ids, mask, query_shard=None), rtol=0, atol=0
    )

    # Canonicalizing the shared host table in place preserves bit-for-bit output
    # eagerly and under CUDA graph replay when wkv keeps FP8 weights; BF16
    # reference weights (e.g. Hopper) must skip canonicalization.
    packed_ptr = host.embed.packed.data_ptr()
    if host.wkv.weight.dtype == torch.float8_e4m3fn:
        assert host.prepare_mxfp8_rows(sync=True)
        assert host.embed._mxfp8_canonical
        assert host.embed.packed.data_ptr() == packed_ptr
        with pytest.raises(RuntimeError, match="canonicalized"):
            host.embed(ids, query_shard=None)
        torch.testing.assert_close(
            host(hidden, ids, mask, query_shard=None),
            gpu(hidden, ids, mask, query_shard=None),
            rtol=0,
            atol=0,
        )
        torch.cuda.synchronize()
        canonical_graph = torch.cuda.CUDAGraph()
        with _graph_capture(canonical_graph):
            canonical_captured = host(hidden, ids, mask, query_shard=None)
        hashes.copy_(torch.randint(0, 72, (5, 2, 6), device="cuda:0"))
        canonical_graph.replay()
        torch.testing.assert_close(
            canonical_captured,
            gpu(hidden, ids, mask, query_shard=None),
            rtol=0,
            atol=0,
        )
    else:
        assert not host.prepare_mxfp8_rows(sync=True)
        assert not host.embed._mxfp8_canonical
        torch.testing.assert_close(
            host(hidden, ids, mask, query_shard=None),
            gpu(hidden, ids, mask, query_shard=None),
            rtol=0,
            atol=0,
        )


def _mxfp8_quant():
    return Mxfp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
        }
    )


def _unpack_scale_words(words: torch.Tensor) -> torch.Tensor:
    """Packed int32 [T, K / 128] scale words as canonical uint8 [T, K / 32]."""
    words = words.cpu()
    lanes = [(words >> (8 * lane)) & 0xFF for lane in range(4)]
    return torch.stack(lanes, dim=-1).flatten(1).to(torch.uint8)


def test_engram_rows_follow_the_scale_layout_wkv_reads():
    """Verify wkv scale-layout selection and prefetched-row guards.

    Checks that wkv reads packed scale words once DeepGEMM's projection holds
    int32 weight scales and K spans whole words (while int16 projection scales
    keep canonical), and that non-MXFP8 lookups reject prefetched rows.
    """
    wide_config = _config()
    wide_config.engram_head_dim = 64
    models = [
        DeepseekV41Engram(
            config,
            1,
            _mapping(0, 1, 1),
            v41_mxfp8_config(_mxfp8_quant()),
            "model.layers.1.engram",
            "cpu",
            _SHARED_MMAP,
        )
        for config in (_config(), wide_config)
    ]
    narrow, wide = models
    for model in models:
        assert model.wkv_scale_layout() == "canonical"
        # Non-int32 projection scales (e.g. int16) keep canonical layout.
        model.wkv.quant_method.projection_weight_scales = torch.zeros(
            1, dtype=torch.int16
        )
        assert model.wkv_scale_layout() == "canonical"
        # DeepGEMM projection keeps int32 packed weight scales.
        model.wkv.quant_method.projection_weight_scales = torch.zeros(
            1, dtype=torch.int32
        )
    assert narrow.wkv.weight.shape[1] == 192 and wide.wkv.weight.shape[1] == 384
    assert narrow.wkv_scale_layout() == "canonical"
    assert wide.wkv_scale_layout() == "packed"
    ids = torch.zeros(2, wide.n_hash_cols, dtype=torch.int64)
    hidden = torch.zeros(2, 4, 32, dtype=torch.bfloat16)
    mask = torch.ones(2, dtype=torch.bool)
    # CPU IDs take the BF16 lookup.
    assert not wide.serves_mxfp8_rows(ids)
    rows = (
        torch.zeros(2, 384, dtype=torch.float8_e4m3fn),
        torch.zeros(2, 3, dtype=torch.int32),
    )
    with pytest.raises(ValueError, match="MXFP8 lookup"):
        wide(hidden, ids, mask, query_shard=None, prefetched=rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_engram_rows_carry_the_scale_layout_wkv_reads():
    """Verify packed-scale Engram gather, side-stream prefetch, and graphs.

    With DeepGEMM's projection serving wkv, checks that the gather writes its
    packed scale words directly matching canonical codes/exponents, stays
    within GEMM rounding of the BF16 lookup, matches side-stream prefetched
    rows, and replays identically from a CUDA graph.
    """
    config = _config()
    config.hidden_size = 128  # wkv N = 640, whole DeepGEMM N tiles.
    config.engram_head_dim = 64  # wkv K = 6 * 64 = 384, whole packed words.
    torch.manual_seed(13)
    codes, scales = _weights(72, 64)
    weight = (torch.randn(640, 384) * 4).to(torch.float8_e4m3fn)
    models = []
    for host_table in (False, True):
        model = DeepseekV41Engram(
            config,
            1,
            _mapping(0, 1, 1),
            v41_mxfp8_config(_mxfp8_quant()),
            "model.layers.1.engram",
            "cuda:0",
            _SHARED_MMAP if host_table else None,
        )
        model.embed.weight_loader(model.embed.weight, codes)
        model.embed.weight_loader(model.embed.scale, scales)
        model.wkv.weight.weight_loader(
            model.wkv.weight, weight, shard_id=None, begin_size=None
        )
        model.wkv.weight_scale_inv.weight_loader(
            model.wkv.weight_scale_inv, torch.full((20, 12), 121, dtype=torch.uint8)
        )
        model.wkv.quant_method.process_weights_after_loading(model.wkv)
        models.append(model)
    gpu, host = models
    if host.wkv_scale_layout() != "packed":
        pytest.skip("DeepGEMM's projection does not serve wkv on this GPU")
    hashes = torch.randint(0, 72, (5, 2, 6), device="cuda:0")
    hashes[1, 0, 2], hashes[3, 0, 5] = -1, 72
    ids = hashes[:, 0]
    hidden = torch.randn(5, 4, 128, dtype=torch.bfloat16, device="cuda:0")
    mask = torch.tensor([True, True, False, True, True], device="cuda:0")
    assert host.serves_mxfp8_rows(ids)

    packed_codes, packed_scales = host.mxfp8_rows(ids)
    canonical_codes, canonical_scales = host.embed.mxfp8_rows(
        ids, scale_layout="canonical"
    )
    assert packed_scales.dtype == torch.int32 and packed_scales.stride() == (1, 8)
    assert torch.equal(
        packed_codes.view(torch.uint8), canonical_codes.view(torch.uint8)
    )
    assert torch.equal(_unpack_scale_words(packed_scales), canonical_scales.cpu())

    actual = host(hidden, ids, mask, query_shard=None)
    # The BF16 lookup reaches a different GEMM, so only rounding may differ.
    torch.testing.assert_close(
        actual, gpu(hidden, ids, mask, query_shard=None), rtol=0.02, atol=0.02
    )
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        rows = host.mxfp8_rows(ids)
    torch.cuda.current_stream().wait_stream(side)
    for tensor in rows:
        tensor.record_stream(torch.cuda.current_stream())
    assert torch.equal(
        host(hidden, ids, mask, query_shard=None, prefetched=rows), actual
    )

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with _graph_capture(graph):
        captured = host(hidden, ids, mask, query_shard=None)
    hashes.copy_(torch.randint(0, 72, (5, 2, 6), device="cuda:0"))
    graph.replay()
    assert torch.equal(captured, host(hidden, ids, mask, query_shard=None))


def test_host_table_prepare_mxfp8_rows_canonicalizes_in_place(monkeypatch):
    """Verify in-place MXFP8 canonicalization, BF16 guard, and reload reset.

    Checks CUDA-less skip, CPU in-place parity and idempotency, explicit
    BF16-reader rejection on canonicalized tables, and canonical-state reset
    after writer and follower weight reloads.
    """
    quant = Mxfp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
        }
    )
    torch.manual_seed(19)
    codes, scales = _weights(72, 32)
    model = DeepseekV41Engram(
        _config(),
        1,
        _mapping(0, 1, 1),
        v41_mxfp8_config(quant),
        "model.layers.1.engram",
        "cpu",
        EngramHostAlloc("shared", "mmap", "writer"),
    )
    model.embed.weight_loader(model.embed.weight, codes)
    model.embed.weight_loader(model.embed.scale, scales)
    assert model.embed.has_full_packed_table
    assert not model.embed._mxfp8_canonical
    packed_ptr = model.embed.packed.data_ptr()

    # Without CUDA, DeepseekV41Engram.prepare_mxfp8_rows skips
    # canonicalization rather than running a slow host-CPU pass at boot,
    # keeping BF16 forward valid.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not model.prepare_mxfp8_rows(sync=False)
    assert not model.embed._mxfp8_canonical

    # An Fp8LinearMethod holding BF16 weights (e.g. Hopper reference path
    # before process_weights_after_loading) must also leave the table
    # uncanonicalized so BF16 forward continues to work.
    bf16_wkv_model = DeepseekV41Engram(
        _config(),
        1,
        _mapping(0, 1, 1),
        v41_mxfp8_config(quant),
        "model.layers.1.engram",
        "cpu",
        EngramHostAlloc("shared", "mmap", "writer"),
    )
    bf16_wkv_model.embed.weight_loader(bf16_wkv_model.embed.weight, codes)
    bf16_wkv_model.embed.weight_loader(bf16_wkv_model.embed.scale, scales)
    bf16_wkv_model.wkv.weight = torch.nn.Parameter(
        bf16_wkv_model.wkv.weight.to(torch.bfloat16), requires_grad=False
    )
    bf16_wkv_model.embed._host_gpu_registered = True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert not bf16_wkv_model.prepare_mxfp8_rows(sync=False)
    assert not bf16_wkv_model.embed._mxfp8_canonical
    ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
    bf16_before = model.embed(ids, query_shard=None)
    assert bf16_before.dtype == torch.bfloat16

    expected = model.embed.packed.clone()
    from tokenspeed_kernel.ops.embedding import host_gather

    host_gather.canonicalize_mxfp8_table(expected, device="cpu")
    assert model.embed.prepare_mxfp8_rows(device=torch.device("cpu"), sync=False)
    assert model.embed._mxfp8_canonical
    assert model.embed.packed.data_ptr() == packed_ptr
    assert torch.equal(model.embed.packed, expected)
    # Second call is a no-op.
    assert not model.embed.prepare_mxfp8_rows(device=torch.device("cpu"), sync=False)
    # Non-MXFP8 BF16 reader fails explicitly on a canonicalized table.
    with pytest.raises(RuntimeError, match="canonicalized"):
        model.embed(ids, query_shard=None)

    # Reloading weights resets canonical state on both writer and follower paths
    # and restores BF16 forward access.
    model.embed.weight_loader(model.embed.weight, codes)
    model.embed.weight_loader(model.embed.scale, scales)
    assert not model.embed._mxfp8_canonical
    torch.testing.assert_close(
        model.embed(ids, query_shard=None), bf16_before, rtol=0, atol=0
    )
    assert model.embed.prepare_mxfp8_rows(device=torch.device("cpu"), sync=False)
    assert model.embed._mxfp8_canonical

    class _DummySlice:
        """Slice placeholder; a follower's load_sharded never reads it."""

        def get_shape(self):
            return (72, 32)

    model.embed._shared_writer = False
    model.embed.load_sharded("weight", _DummySlice(), 16)
    assert not model.embed._mxfp8_canonical


def test_post_load_weights_barriers_once_across_engram_layers(monkeypatch):
    """Verify post_load_weights runs one shared barrier across Engram layers.

    Checks that multiple Engram layers prepare with sync=False before a single
    barrier, and that ranks with zero Engram layers still enter that barrier.
    """
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM

    quant = Mxfp8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
        }
    )
    v41_quant = v41_mxfp8_config(quant)
    called_sync = []

    class _StubModel(torch.nn.Module):
        """Model shell with the fields post_load_weights reads."""

        def __init__(self, layers):
            super().__init__()
            self.config = _config()
            self.engram_host_layout = "shared"
            self.engrams = torch.nn.ModuleList(layers)

    # Two Engram layers on this rank: post_load_weights passes sync=False to
    # each layer and runs exactly ONE barrier at the end.
    eng1 = DeepseekV41Engram(
        _config(),
        1,
        _mapping(0, 1, 1),
        v41_quant,
        "model.layers.1.engram",
        "cpu",
        EngramHostAlloc("shared", "mmap", "writer"),
    )
    eng2 = DeepseekV41Engram(
        _config(),
        1,
        _mapping(0, 1, 1),
        v41_quant,
        "model.layers.2.engram",
        "cpu",
        EngramHostAlloc("shared", "mmap", "writer"),
    )
    for eng in (eng1, eng2):
        monkeypatch.setattr(
            eng,
            "prepare_mxfp8_rows",
            lambda *, sync, _e=eng: called_sync.append(sync) or True,
        )

    barriers = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: barriers.append(1))

    holder_two = torch.nn.Module()
    holder_two._weight_update_active = False
    holder_two.monokernel = None
    holder_two.model = _StubModel([eng1, eng2])
    DeepseekV41ForCausalLM.post_load_weights(holder_two)
    assert called_sync == [False, False]
    assert len(barriers) == 1

    # Zero Engram layers on this rank (e.g. a stage without Engram): still
    # enters the same single barrier so ranks stay in lockstep.
    barriers.clear()
    holder_zero = torch.nn.Module()
    holder_zero._weight_update_active = False
    holder_zero.monokernel = None
    holder_zero.model = _StubModel([])
    DeepseekV41ForCausalLM.post_load_weights(holder_zero)
    assert len(barriers) == 1


def test_distributed_four_way_lookup(monkeypatch):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("launch with torchrun --nproc_per_node=4")
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    rank = int(os.environ["RANK"])
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    torch.cuda.set_device(device)
    mapping = _mapping(rank, 4, 4)
    for key, value in dict(
        mapping=mapping,
        chunked_prefill_size=16,
        max_num_seqs=4,
        max_prefill_tokens=16,
        max_model_len=32,
        speculative_algorithm=None,
    ).items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    process_group_manager.init_distributed(
        mapping,
        distributed_init_method="env://",
        backend="nccl",
        timeout=60,
        device_id=device,
    )
    process_group_manager.init_process_group(mapping.attn.tp_group, backend="nccl")
    try:
        codes, scales = _weights(19, 64)
        table = RowShardedEngramEmbedding(19, 64, mapping, device, None, 1)
        table.weight_loader(table.weight, codes)
        table.weight_loader(table.scale, scales)
        ids = torch.tensor([[0, 4, 5, 9, 10, 14, 15, 18]], device=device)
        torch.testing.assert_close(
            table(ids, query_shard=None),
            _dequant(codes, scales)[ids.cpu()].to(device),
            rtol=0,
            atol=0,
        )
        from tokenspeed.runtime.execution.query_shard import QueryShardPlan

        for rows in (7, 2):
            full_ids = torch.arange(rows * 3, device=device).reshape(rows, 3) % 19
            plan = QueryShardPlan.from_forward(
                total_tokens=rows, input_lengths=[rows], size=4, rank=rank, device="cpu"
            )
            actual = table(full_ids[plan.local_row_ids], query_shard=plan)
            expected = _dequant(codes, scales)[full_ids.cpu()][plan.local_row_ids]
            torch.testing.assert_close(actual, expected.to(device), rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()


def test_local_snapshot_reference_parity():
    directory = os.environ.get("DEEPSEEK_V41_REFERENCE_DIR")
    if directory is None:
        pytest.skip("set DEEPSEEK_V41_REFERENCE_DIR for local upstream parity")
    from transformers import PreTrainedTokenizerFast

    snapshot = Path(directory)
    config = SimpleNamespace(
        **json.loads((snapshot / "config.json").read_text())["text_config"]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(snapshot / "tokenizer.json"))
    spec = importlib.util.spec_from_file_location(
        "_v41_reference_engram", snapshot / "inference/engram.py"
    )
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    state = EngramHashState(config, tokenizer, "cpu")
    quant = Fp8Config.from_config(
        json.loads((snapshot / "config.json").read_text())["quantization_config"]
    )
    full = DeepseekV41Engram(
        config,
        1,
        _mapping(0, 4, 4),
        v41_mxfp8_config(quant),
        "model.layers.1.engram",
        "meta",
        None,
    )
    assert full.wkv.weight.shape == (25600, 6144)
    assert full.wkv.weight_scale_inv.shape == (25600, 192)
    assert full.q_weight.shape == full.k_weight.shape == (4, 5120)
    assert full.embed.weight.shape == (96001542, 256)
    token_map, vocab_size = reference.build_compressed_token_map(tokenizer)
    assert vocab_size == 99092
    assert state.token_map.tolist() == token_map
    torch.testing.assert_close(
        state.multipliers,
        reference.compute_hash_multipliers((1, 14), 4, vocab_size),
        rtol=0,
        atol=0,
    )
    args = SimpleNamespace(
        **vars(config),
        engram_pad_id=config.engram_pad_token_id,
        max_batch_size=2,
        max_seq_len=16,
    )
    layout = reference.EngramLayout.from_args(args)
    assert state.layout.primes == layout.primes
    ref_hash = reference.NgramHashState(args, layout, tokenizer)
    ids = torch.tensor(
        [[0, 3, 700, 12456, 129264, 129264, 500, 1], [0, 2, 3, 4, 5, 6, 7, 8]]
    )
    mask = ids != 129264
    histories = ids.masked_fill(~mask, -1).tolist()
    previous = build_engram_previous_tokens(
        histories, [0] * 8 + [1] * 8, list(range(8)) * 2
    ).reshape(2, 8, 3)
    expected = ref_hash(ids, start_pos=0, token_mask=mask)
    torch.testing.assert_close(state(ids, previous, mask), expected, rtol=0, atol=0)
    for begin, end in ((0, 3), (3, 5), (5, 8)):
        torch.testing.assert_close(
            state(ids[:, begin:end], previous[:, begin:end], mask[:, begin:end]),
            ref_hash(ids[:, begin:end], start_pos=begin, token_mask=mask[:, begin:end]),
            rtol=0,
            atol=0,
        )
    # Execute the actual upstream gate method without importing its GPU kernels.
    tree = ast.parse((snapshot / "inference/model.py").read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Engram"
    )
    forward = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    namespace = {"torch": torch}
    exec(
        compile(
            ast.Module(body=[forward], type_ignores=[]),
            "reference_engram_forward",
            "exec",
        ),
        namespace,
    )
    model = _model("cpu", None)
    codes, scales = _weights(72, 32)
    model.embed.weight_loader(model.embed.weight, codes)
    model.embed.weight_loader(model.embed.scale, scales)
    torch.manual_seed(41)
    model.wkv.weight.data.copy_(torch.randn(160, 192) * 0.02)
    hidden = torch.randn(2, 3, 4, 32, dtype=torch.bfloat16)
    hash_ids = torch.randint(72, (2, 3, 6))
    token_mask = torch.tensor([[True, False, True], [False, True, True]])
    ref_model = SimpleNamespace(
        embed=model.embed,
        wkv=lambda x: F.linear(x, model.wkv.weight),
        q_weight=model.q_weight,
        k_weight=model.k_weight,
        hc_mult=4,
        dim=32,
        eps=1e-20,
        clamp_value=1e-6,
    )
    torch.testing.assert_close(
        model(hidden, hash_ids, token_mask, query_shard=None),
        namespace["forward"](ref_model, hidden, hash_ids, token_mask),
        rtol=0,
        atol=0,
    )


def test_host_table_matches_gpu_shard_and_skips_allreduce(tmp_path, monkeypatch):
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    rows, width = 19, 64
    codes, scales = _weights(rows, width)
    path = tmp_path / "table.safetensors"
    save_file(
        {"weight": codes, "scale": scales.view(torch.float8_e8m0fnu)},
        str(path),
        metadata=None,
    )
    reduces = []

    def reduce_local(tensor, group, backend, op):
        reduces.append(group)
        return tensor

    monkeypatch.setattr(engram, "all_reduce", reduce_local)
    indices = torch.tensor([[0, 4, 5, 9, 10, 14, 15, 18, -1, 19]])
    sharded = []
    for rank in range(4):
        embed = RowShardedEngramEmbedding(
            rows, width, _mapping(rank, 4, 4), "cpu", None, 1
        )
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            embed.load_sharded("weight", handle.get_slice("weight"), 4)
            embed.load_sharded("scale", handle.get_slice("scale"), 4)
        sharded.append(embed(indices, query_shard=None))
    gpu_path = torch.stack(sharded).sum(0)
    assert reduces
    host = RowShardedEngramEmbedding(
        rows, width, _mapping(0, 4, 4), "cpu", _SHARED_MMAP, 1
    )
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        host.load_sharded("weight", handle.get_slice("weight"), 4)
        host.load_sharded("scale", handle.get_slice("scale"), 4)
    reduces.clear()
    plan = QueryShardPlan.from_forward(
        total_tokens=4, input_lengths=[4], size=4, rank=0, device="cpu"
    )
    for query_shard in (None, plan):
        host_out = host(indices, query_shard=query_shard)
        torch.testing.assert_close(host_out, gpu_path, rtol=0, atol=0)
    assert reduces == []
    assert host.weight.shape == (rows, width)


def test_host_table_meta_keeps_full_rows():
    table = RowShardedEngramEmbedding(
        384016682, 256, _mapping(0, 4, 4), "meta", _SHARED_MMAP, 14
    )
    assert table.weight.shape == (384016682, 256)
    assert table.scale.shape == (384016682, 8)
    assert table.row_start == 0 and table.row_end == 384016682


def test_engram_host_table_server_arg():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(["--model", "x", "--engram-host-table"])
    assert args.engram_host_table is True
    assert args.engram_host_table_layout == "auto"
    args = parser.parse_args(["--model", "x", "--no-engram-host-table"])
    assert args.engram_host_table is False
    args = parser.parse_args(
        ["--model", "x", "--engram-host-table-dir", "/scratch/engram"]
    )
    assert args.engram_host_table_dir == "/scratch/engram"
    args = parser.parse_args(
        ["--model", "x", "--engram-host-table", "--engram-host-table-layout", "sharded"]
    )
    assert args.engram_host_table_layout == "sharded"
    assert args.engram_host_table_alloc == "auto"
    assert args.engram_host_table_numa == "interleave"
    args = parser.parse_args(
        [
            "--model",
            "x",
            "--engram-host-table-alloc",
            "mmap",
            "--engram-host-table-numa",
            "writer",
        ]
    )
    assert (args.engram_host_table_alloc, args.engram_host_table_numa) == (
        "mmap",
        "writer",
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "x", "--engram-host-table-alloc", "thp"])


@pytest.mark.parametrize("nodes,devices_per_node", [(1, 8), (2, 4), (8, 8)])
def test_ascend_engram_group_spans_engine_ranks(nodes, devices_per_node):
    pytest.importorskip("torch_npu")
    from tokenspeed.runtime.utils.server_args import ServerArgs

    world = nodes * devices_per_node
    args = dict(
        model="x",
        device="npu",
        disable_prefill_graph=True,
        disable_pdl=True,
        nnodes=nodes,
        node_rank=0,
        world_size=world,
        nprocs_per_node=devices_per_node,
        attn_tp_size=1,
        data_parallel_size=world,
    )
    full = ServerArgs(**args, engram_group_size=world)
    full.mapping.rank = world - 1
    assert full.mapping.world_group == tuple(range(world))
    with pytest.raises(ValueError, match="all engine ranks"):
        ServerArgs(**args, engram_group_size=world // 2)
    with pytest.raises(ValueError, match="immutable"):
        ServerArgs(
            **args,
            engram_group_size=world,
            enable_memory_saver=True,
            weight_memory_policy="cpu_backup",
        )


def test_engram_group_server_args_take_tcp_stores_and_runai_streamer():
    """Groups accept tcp:// stores and runai_streamer; bad values fail early."""
    from tokenspeed.runtime.utils.server_args import ServerArgs

    group = {"model": "x", "engram_group_size": 2}
    for store in ("/shared/run-42/engram", "tcp://10.0.0.1:29600"):
        for load_format in ("auto", "safetensors", "runai_streamer", "dummy"):
            args = ServerArgs(
                **group, engram_group_store=store, load_format=load_format
            )
            assert (args.engram_group_store, args.load_format) == (store, load_format)
    with pytest.raises(ValueError, match="HOST:PORT"):
        ServerArgs(**group, engram_group_store="tcp://10.0.0.1")
    with pytest.raises(ValueError, match="runai_streamer or dummy loading"):
        ServerArgs(**group, engram_group_store="tcp://10.0.0.1:29600", load_format="pt")


def test_engram_group_server_args_allow_world_size_divisors():
    """CUDA engines accept group sizes dividing world_size or >= world_size."""
    from tokenspeed.runtime.utils.server_args import ServerArgs

    base = dict(
        model="x",
        nnodes=4,
        node_rank=0,
        world_size=16,
        nprocs_per_node=4,
        attn_tp_size=1,
        data_parallel_size=16,
        engram_group_store="tcp://10.0.0.1:29600",
    )
    for size in (2, 4, 8, 16, 32):
        args = ServerArgs(**base, engram_group_size=size)
        assert args.engram_group_size == size

    for bad_size in (3, 6, 12):
        with pytest.raises(ValueError, match="divide the engine world size"):
            ServerArgs(**base, engram_group_size=bad_size)


def test_resolve_engram_host_alloc_follows_the_cli(monkeypatch):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "engram_host_table_alloc", "mmap")
    monkeypatch.setitem(global_server_args_dict, "engram_host_table_numa", "writer")
    for requested, tp, layout in (
        ("auto", 1, "shared"),
        ("auto", 4, "sharded"),
        ("shared", 4, "shared"),
        ("sharded", 1, "sharded"),
    ):
        monkeypatch.setitem(
            global_server_args_dict, "engram_host_table_layout", requested
        )
        assert engram.resolve_engram_host_alloc(tp) == EngramHostAlloc(
            layout, "mmap", "writer"
        )


def test_host_sharded_table_matches_gpu_and_allreduces(tmp_path, monkeypatch):
    rows, width = 19, 64
    codes, scales = _weights(rows, width)
    path = tmp_path / "table.safetensors"
    save_file(
        {"weight": codes, "scale": scales.view(torch.float8_e8m0fnu)},
        str(path),
        metadata=None,
    )
    reduces = []

    def reduce_local(tensor, group, backend, op):
        reduces.append(group)
        return tensor

    monkeypatch.setattr(engram, "all_reduce", reduce_local)
    indices = torch.tensor([[0, 4, 5, 9, 10, 14, 15, 18, -1, 19]])
    gpu_parts = []
    host_parts = []
    for rank in range(4):
        mapping = _mapping(rank, 4, 4)
        gpu = RowShardedEngramEmbedding(rows, width, mapping, "cpu", None, 1)
        host = RowShardedEngramEmbedding(rows, width, mapping, "cpu", _SHARDED_MMAP, 1)
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            gpu.load_sharded("weight", handle.get_slice("weight"), 4)
            gpu.load_sharded("scale", handle.get_slice("scale"), 4)
            host.load_sharded("weight", handle.get_slice("weight"), 4)
            host.load_sharded("scale", handle.get_slice("scale"), 4)
        assert host.weight.shape == gpu.weight.shape
        assert host.row_start == gpu.row_start
        assert host.weight.engram_row_sharded
        gpu_parts.append(gpu(indices, query_shard=None))
        host_parts.append(host(indices, query_shard=None))
    assert reduces
    torch.testing.assert_close(
        torch.stack(host_parts).sum(0),
        torch.stack(gpu_parts).sum(0),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("layout, tp_size", [("sharded", 4), ("shared", 1)])
def test_host_table_gathers_each_packed_row_once(monkeypatch, layout, tp_size):
    """The BF16 host path makes one gather per forward over the packed table:
    every host pass costs one random-row lookup per id, so gathering the codes
    and scales views separately would fetch each row twice. On CPU the gather
    is a torch index, so counting calls through the real gather is the only
    way to observe a single pass. Each rank's partial is also checked bit for bit."""
    rows, width = 19, 64
    codes, scales = _weights(rows, width)
    gather = engram.host_gather.uint8_row_gather
    tables = []

    def counting_gather(table, indices, out):
        tables.append(table)
        return gather(table, indices, out)

    monkeypatch.setattr(engram.host_gather, "uint8_row_gather", counting_gather)
    monkeypatch.setattr(engram, "all_reduce", lambda tensor, **kwargs: tensor)
    # One layer's slice of [tokens, layers, columns] hashes: rows of every TP
    # rank, and the invalid ids -1, 19 and 20.
    ids = (torch.arange(60).reshape(5, 2, 6) * 7 % 22 - 1)[:, 0]
    valid = (ids >= 0) & (ids < rows)
    expected = _dequant(codes, scales)[ids.clamp(0, rows - 1)]
    for rank in range(tp_size):
        table = RowShardedEngramEmbedding(
            rows,
            width,
            _mapping(rank, tp_size, 4),
            "cpu",
            EngramHostAlloc(layout, "mmap", "writer"),
            1,
        )
        table.weight_loader(table.weight, codes)
        table.weight_loader(table.scale, scales)
        tables.clear()
        actual = table(ids, query_shard=None)
        assert len(tables) == 1
        assert tables[0].data_ptr() == table.packed.data_ptr()
        assert tables[0].shape == (table.part_num_embeddings, width + width // 32)
        assert tables[0].is_contiguous()
        local = valid & (ids >= table.row_start) & (ids < table.row_end)
        torch.testing.assert_close(
            actual, expected.masked_fill(~local.unsqueeze(-1), 0), rtol=0, atol=0
        )


def test_host_sharded_meta_keeps_rank_rows():
    table = RowShardedEngramEmbedding(
        384016682, 256, _mapping(1, 4, 4), "meta", _SHARDED_MMAP, 14
    )
    assert table.weight.shape == (96004171, 256)
    assert table.row_start == 96004171
    assert table.row_end == 192008342


def test_advise_hugepages_is_linux_only(monkeypatch):
    from tokenspeed.runtime.models.deepseek_v41_engram import _advise_hugepages

    called = []

    def fake_madvise(addr, size, advice):
        called.append(int(advice))
        return 0

    class FakeLibc:
        madvise = staticmethod(fake_madvise)

    monkeypatch.setattr(engram.sys, "platform", "darwin")
    monkeypatch.setattr(engram.ctypes.util, "find_library", lambda name: "c")
    monkeypatch.setattr(engram.ctypes, "CDLL", lambda name: FakeLibc())
    buffer = engram.np.empty(4096, dtype=engram.np.uint8)
    _advise_hugepages(buffer, 4096)
    assert called == []
    monkeypatch.setattr(engram.sys, "platform", "linux")
    _advise_hugepages(buffer, 4096)
    assert called == [14]


def test_host_table_dir_skips_small_shm(monkeypatch, tmp_path):
    from tokenspeed.runtime.models.deepseek_v41_engram import _host_table_dir
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict["engram_host_table_dir"] = None

    class Usage:
        def __init__(self, free):
            self.free = free

    def fake_usage(path):
        if path == "/dev/shm":
            return Usage(32 * 1024**3)
        return Usage(8 * 1024**4)

    monkeypatch.setattr(engram.shutil, "disk_usage", fake_usage)
    monkeypatch.setattr(engram.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(engram.os, "access", lambda p, mode: True)
    chosen = _host_table_dir(90 * 1024**3)
    assert chosen != "/dev/shm"
    global_server_args_dict["engram_host_table_dir"] = str(tmp_path)
    assert _host_table_dir(90 * 1024**3) == str(tmp_path)
    global_server_args_dict["engram_host_table_dir"] = None


def test_host_table_job_id_is_pid_scoped(tmp_path, monkeypatch):
    from tokenspeed.runtime.models.deepseek_v41_engram import (
        _engram_host_table_path,
        _host_table_job_id,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict["engram_host_table_dir"] = str(tmp_path)
    engram._HOST_TABLE_JOB_ID = None
    path = _engram_host_table_path(14, "weight", 1024)
    assert str(os.getpid()) in path
    assert path.startswith(str(tmp_path))
    assert _host_table_job_id() == str(os.getpid())
    global_server_args_dict["engram_host_table_dir"] = None
    engram._HOST_TABLE_JOB_ID = None


def test_checkpoint_filter_skips_engram_embed_only():
    from tokenspeed.runtime.models.deepseek_v41_engram import (
        is_engram_embed_checkpoint_name,
    )

    assert is_engram_embed_checkpoint_name("layers.1.engram.embed.weight")
    assert is_engram_embed_checkpoint_name("model.layers.1.engram.embed.scale")
    assert not is_engram_embed_checkpoint_name("layers.1.engram.wkv.weight")
    assert not is_engram_embed_checkpoint_name("layers.0.attn.wq_a.weight")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_host_table_gather_matches_device_shard():
    codes, scales = _weights(72, 32)
    device_embed = RowShardedEngramEmbedding(
        72, 32, _mapping(0, 1, 1), "cuda:0", None, 1
    )
    device_embed.weight_loader(device_embed.weight, codes)
    device_embed.weight_loader(device_embed.scale, scales)
    host_embed = RowShardedEngramEmbedding(
        72, 32, _mapping(0, 1, 1), "cpu", _SHARED_MMAP, 1
    )
    host_embed.weight_loader(host_embed.weight, codes)
    host_embed.weight_loader(host_embed.scale, scales)
    ids = torch.tensor([3, 4, 5, 0, 71], device="cuda:0")
    torch.testing.assert_close(
        host_embed(ids, query_shard=None),
        device_embed(ids, query_shard=None),
        rtol=0,
        atol=0,
    )
    host_embed._register_host_for_gpu = lambda: (_ for _ in ()).throw(
        AssertionError("host gather must not register")
    )
    host_embed(ids, query_shard=None)
    torch.cuda.synchronize()
    weight = host_embed.weight.detach()
    scale = host_embed.scale.detach()
    del host_embed
    gc.collect()
    assert not weight.is_pinned()
    assert not scale.is_pinned()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_shared_file_host_table_is_registered_and_gathers(tmp_path, monkeypatch):
    """A shared table's registered-mmap fallback: the writer maps the job file
    in the default host-table directory, registers it for the GPU and unlinks
    it, and the GPU gathers from it like the device shard.

    One process plays a host's writer: a one-rank group that reports two ranks.
    mmap mode runs no collective that would notice, so this runs on one GPU.
    """
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "engram_host_table_dir", None)
    monkeypatch.setattr(engram, "_HOST_TABLE_JOB_ID", None)
    monkeypatch.setenv("LOCAL_RANK", "0")
    codes, scales = _weights(72, 32)
    device_embed = RowShardedEngramEmbedding(
        72, 32, _mapping(0, 1, 1), "cuda:0", None, 1
    )
    device_embed.weight_loader(device_embed.weight, codes)
    device_embed.weight_loader(device_embed.scale, scales)
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=60),
    )
    try:
        with monkeypatch.context() as patch:
            patch.setattr(dist, "get_world_size", lambda group=None: 2)
            path = engram._engram_host_table_path(1, "packed", 72 * 33)
            host_embed = RowShardedEngramEmbedding(
                72, 32, _mapping(0, 1, 1), "cpu", _SHARED_MMAP, 1
            )
    finally:
        dist.destroy_process_group()
    assert host_embed.cumem is None and host_embed._mmap_keep
    assert host_embed._mmap_keep[0].filename == path
    assert not os.path.exists(path)
    assert host_embed.packed.is_pinned()
    host_embed.weight_loader(host_embed.weight, codes)
    host_embed.weight_loader(host_embed.scale, scales)
    ids = torch.tensor([3, 4, 5, 0, 71], device="cuda:0")
    torch.testing.assert_close(
        host_embed(ids, query_shard=None),
        device_embed(ids, query_shard=None),
        rtol=0,
        atol=0,
    )
    torch.cuda.synchronize()
    packed = host_embed.packed
    del host_embed
    gc.collect()
    assert not packed.is_pinned()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_host_sharded_table_matches_device_shard_and_graph_replay(
    monkeypatch,
):
    """Each attention-TP rank's packed host shard (264-byte rows) gives its
    device shard's partial bit for bit, eagerly and replayed in a graph."""
    monkeypatch.setattr(engram, "all_reduce", lambda tensor, **kwargs: tensor)
    rows, width = 75, 256
    codes, scales = _weights(rows, width)
    ids = torch.randint(-2, rows + 2, (9, 24), device="cuda:0")
    for rank in range(4):
        mapping = _mapping(rank, 4, 4)
        device_embed = RowShardedEngramEmbedding(
            rows, width, mapping, "cuda:0", None, 1
        )
        host_embed = RowShardedEngramEmbedding(
            rows, width, mapping, "cpu", _SHARDED_MMAP, 1
        )
        for embed in (device_embed, host_embed):
            embed.weight_loader(embed.weight, codes)
            embed.weight_loader(embed.scale, scales)
        expected = device_embed(ids, query_shard=None)
        torch.testing.assert_close(
            host_embed(ids, query_shard=None), expected, rtol=0, atol=0
        )
        graph = torch.cuda.CUDAGraph()
        with _graph_capture(graph):
            captured = host_embed(ids, query_shard=None)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_cumem_host_table_gathers_and_outlives_its_module():
    """A rank's own cuMem table gathers like the device shard, and a view of it
    stays readable by GPU kernels after the module is gone."""
    from tokenspeed_kernel.ops.embedding import host_gather

    if host_memory.probe_host_memory(0, False):
        pytest.skip(host_memory.probe_host_memory(0, False))
    codes, scales = _weights(72, 32)
    device_embed = RowShardedEngramEmbedding(
        72, 32, _mapping(0, 1, 1), "cuda:0", None, 1
    )
    device_embed.weight_loader(device_embed.weight, codes)
    device_embed.weight_loader(device_embed.scale, scales)
    host_embed = RowShardedEngramEmbedding(
        72,
        32,
        _mapping(0, 1, 1),
        "cuda:0",
        EngramHostAlloc("shared", "cumem", "interleave"),
        1,
    )
    host_embed.weight_loader(host_embed.weight, codes)
    host_embed.weight_loader(host_embed.scale, scales)
    assert host_embed.cumem is not None
    assert host_embed.cumem.numa_nodes == (host_memory.host_numa_node(0),)
    ids = torch.tensor([3, 4, 5, 0, 71], device="cuda:0")
    torch.testing.assert_close(
        host_embed(ids, query_shard=None),
        device_embed(ids, query_shard=None),
        rtol=0,
        atol=0,
    )
    rows = host_embed.weight.detach().view(torch.uint8)
    del host_embed
    gc.collect()
    gathered = host_gather.uint8_row_gather(rows, ids, None)
    torch.testing.assert_close(
        gathered.cpu(), codes.view(torch.uint8)[ids.cpu()], rtol=0, atol=0
    )


@pytest.mark.parametrize("counts", [(2, 1, 1, 1), (1, 1, 0, 0)])
def test_query_sharded_embedding_matches_full_lookup(monkeypatch, counts):
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    codes, scales = _weights(19, 64)
    ids = torch.arange(sum(counts) * 3).reshape(-1, 3) % 19
    expected = _dequant(codes, scales)[ids]
    tables = []
    partials = []
    # Only transport is mocked: each table computes its actual contribution.
    monkeypatch.setattr(engram, "all_reduce", lambda tensor, **kwargs: tensor)
    for rank in range(4):
        table = RowShardedEngramEmbedding(19, 64, _mapping(rank, 4, 4), "cpu", None, 1)
        table.weight_loader(table.weight, codes)
        table.weight_loader(table.scale, scales)
        tables.append(table)
        partials.append(table(ids, query_shard=None).flatten(1))
    total = torch.stack(partials).sum(0)
    for rank, table in enumerate(tables):
        plan = QueryShardPlan.from_forward(
            total_tokens=sum(counts),
            input_lengths=[sum(counts)],
            size=4,
            rank=rank,
            device="cpu",
        )

        def gather(local, group, row_counts):
            torch.testing.assert_close(local, ids[plan.local_row_ids])
            assert tuple(row_counts) == plan.row_counts
            return plan.to_gather_order(ids)

        def scatter(local, group, row_counts):
            torch.testing.assert_close(
                local, plan.to_gather_order(partials[rank]), rtol=0, atol=0
            )
            return total[plan.local_row_ids]

        monkeypatch.setattr(engram, "token_all_gather_rows", gather)
        monkeypatch.setattr(engram, "token_reduce_scatter", scatter)
        actual = table(ids[plan.local_row_ids], query_shard=plan)
        torch.testing.assert_close(actual, expected[plan.local_row_ids], rtol=0, atol=0)


# Linux mmap constants for the file-backed stand-in of CUDA's memory mapping.
_PROT_NONE, _PROT_READ_WRITE = 0, 3
_MAP_SHARED, _MAP_PRIVATE, _MAP_FIXED = 0x1, 0x2, 0x10
_MAP_ANONYMOUS, _MAP_NORESERVE = 0x20, 0x4000
# libc mmap places the stand-in's chunks, so they are whole OS pages: 4 KiB on
# x86, 64 KiB on aarch64 hosts such as GB300.
_PAGE = mmap.PAGESIZE
# Packed rows take 66 bytes (64 FP8 codes, two E8M0 scales): _ROWS of them fill
# four pages, the last one partly, and row _STRADDLE spans the first boundary.
_ROWS = 200 * _PAGE // 4096
_STRADDLE = _PAGE // 66


def _write_meminfo(root: Path, node: int, total: int, free: int) -> None:
    directory = root / f"node{node}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meminfo").write_text(
        f"Node {node} MemTotal:       {total // 1024} kB\n"
        f"Node {node} MemFree:        {free // 1024} kB\n"
        f"Node {node} Active(file):   0 kB\n"
        f"Node {node} Inactive(file): 0 kB\n"
        f"Node {node} KReclaimable:   0 kB\n"
        f"Node {node} HugePages_Total:     0\n"
    )


class _ChunkFile:
    def __init__(self, path: str, flags: int):
        self.path = path
        self.fd = os.open(path, flags, 0o600)


class _FileChunkDriver:
    """host_memory's CUDA driver calls on a host without a GPU.

    Only the driver is replaced. A chunk is a file whose FABRIC handle is its
    name, so spawned ranks import chunks by name; libc mmap places chunks at
    reserved addresses, as cuMemMap does. Creating a chunk takes its size,
    plus ``extra_use`` bytes that another allocation takes meanwhile, off the
    fake node's MemFree; releasing it gives its size back. ``fail_export``
    and ``fail_import`` make those calls fail with a driver error.
    """

    granule = _PAGE
    _chunk_ids = itertools.count()

    def __init__(
        self,
        directory: Path,
        meminfo: Path,
        numa_node: int,
        fail_export: bool,
        fail_import: bool,
        extra_use: int,
    ):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.meminfo = meminfo
        self.numa_node = numa_node
        self.fail_export = fail_export
        self.fail_import = fail_import
        self.extra_use = extra_use
        self.events: list[tuple] = []
        self._sizes: dict[str, int] = {}
        self._nodes: dict[str, int] = {}
        libc = ctypes.CDLL(None, use_errno=True)
        self._mmap = libc.mmap
        self._mmap.restype = ctypes.c_void_p
        self._mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        self._munmap = libc.munmap
        self._munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    def _place(self, address, nbytes, prot, flags, fd) -> int:
        placed = self._mmap(address, nbytes, prot, flags, fd, 0)
        if placed in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap failed")
        return placed

    def _take(self, node: int, nbytes: int) -> None:
        memory = host_memory.node_memory(node)
        _write_meminfo(self.meminfo, node, memory.total, memory.free - nbytes)

    def ensure_context(self, device_index: int) -> None:
        pass

    def host_numa_node(self, device_index: int) -> int:
        return self.numa_node

    def granularity(self, numa_node: int, exportable: bool) -> int:
        return self.granule

    def create(self, nbytes: int, numa_node: int, exportable: bool) -> _ChunkFile:
        path = str(self.directory / f"chunk-{os.getpid()}-{next(self._chunk_ids)}")
        chunk = _ChunkFile(path, os.O_RDWR | os.O_CREAT | os.O_EXCL)
        os.ftruncate(chunk.fd, nbytes)
        self._sizes[path], self._nodes[path] = nbytes, numa_node
        self._take(numa_node, nbytes + self.extra_use)
        self.events.append(("create", path, numa_node))
        return chunk

    def export(self, handle: _ChunkFile) -> bytes:
        if self.fail_export:
            raise RuntimeError(
                "cuMemExportToShareableHandle failed: CUDA_ERROR_NOT_PERMITTED"
            )
        return handle.path.encode()

    def import_handle(self, data: bytes) -> _ChunkFile:
        if self.fail_import:
            raise RuntimeError(
                "cuMemImportFromShareableHandle failed: CUDA_ERROR_NOT_PERMITTED"
            )
        chunk = _ChunkFile(data.decode(), os.O_RDWR)
        self.events.append(("import", chunk.path))
        return chunk

    def release(self, handle: _ChunkFile) -> None:
        os.close(handle.fd)
        if handle.path in self._sizes:
            self._take(self._nodes[handle.path], -self._sizes.pop(handle.path))
        self.events.append(("release", handle.path))

    def reserve(self, nbytes: int, alignment: int) -> int:
        flags = _MAP_PRIVATE | _MAP_ANONYMOUS | _MAP_NORESERVE
        address = self._place(None, nbytes, _PROT_NONE, flags, -1)
        self.events.append(("reserve", address, nbytes))
        return address

    def free(self, address: int, nbytes: int) -> None:
        assert self._munmap(address, nbytes) == 0
        self.events.append(("free", address, nbytes))

    def map(self, address: int, nbytes: int, handle: _ChunkFile) -> None:
        flags = _MAP_SHARED | _MAP_FIXED
        self._place(address, nbytes, _PROT_READ_WRITE, flags, handle.fd)
        self.events.append(("map", address, nbytes, handle.path))

    def unmap(self, address: int, nbytes: int) -> None:
        # Like cuMemUnmap, keep the range reserved until it is freed.
        flags = _MAP_PRIVATE | _MAP_ANONYMOUS | _MAP_NORESERVE | _MAP_FIXED
        self._place(address, nbytes, _PROT_NONE, flags, -1)
        self.events.append(("unmap", address, nbytes))

    def set_access(
        self, address: int, nbytes: int, device_index: int, numa_node: int
    ) -> None:
        self.events.append(("access", address, nbytes, numa_node))

    def mapped_chunks(self) -> list[tuple[str, int]]:
        """(file, NUMA node) of every chunk mapped so far, in address order."""
        nodes = {e[1]: e[3] for e in self.events if e[0] == "access"}
        return [(e[3], nodes[e[1]]) for e in self.events if e[0] == "map"]

    def all_released(self) -> bool:
        def count(kind, fields):
            return sorted(e[fields] for e in self.events if e[0] == kind)

        acquired = sorted(e[1] for e in self.events if e[0] in ("create", "import"))
        return (
            count("map", slice(1, 3)) == count("unmap", slice(1, 3))
            and count("reserve", slice(1, 3)) == count("free", slice(1, 3))
            and acquired == count("release", 1)
        )


class _Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@contextlib.contextmanager
def _engram_warnings():
    # The Engram logger does not propagate to pytest's capture.
    handler = _Warnings()
    engram.logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        engram.logger.removeHandler(handler)


@pytest.fixture
def file_chunks(tmp_path, monkeypatch):
    """Install a file-backed NVIDIA host memory driver over two 1 GiB NUMA nodes."""
    from tokenspeed.runtime.utils.env import global_server_args_dict

    (tmp_path / "shm").mkdir()
    monkeypatch.setitem(
        global_server_args_dict, "engram_host_table_dir", str(tmp_path / "shm")
    )
    monkeypatch.setattr(host_memory, "_NODE_ROOT", tmp_path / "nodes")
    monkeypatch.setattr(host_memory, "platform_supported", lambda: True)

    def install(free: int, extra_use: int) -> _FileChunkDriver:
        for node in (0, 1):
            _write_meminfo(tmp_path / "nodes", node, 1 << 30, free)
        driver = _FileChunkDriver(
            tmp_path / "chunks", tmp_path / "nodes", 0, False, False, extra_use
        )
        monkeypatch.setattr(host_memory, "_driver", lambda: driver)
        return driver

    host_memory.probe_host_memory.cache_clear()
    yield install
    host_memory.probe_host_memory.cache_clear()


def _expected_lookup(codes, scales, ids):
    rows = codes.shape[0]
    expected = _dequant(codes, scales)[ids.clamp(0, rows - 1)]
    expected[(ids < 0) | (ids >= rows)] = 0
    return expected


def test_cumem_table_of_a_single_rank_is_private_and_matches_the_gpu_path(
    file_chunks, monkeypatch
):
    driver = file_chunks(1 << 30, 0)
    monkeypatch.setattr(engram, "_CUMEM_CHUNK_BYTES", _PAGE)
    codes, scales = _weights(_ROWS, 64)
    table = RowShardedEngramEmbedding(
        _ROWS,
        64,
        _mapping(0, 1, 1),
        "cpu",
        EngramHostAlloc("shared", "cumem", "interleave"),
        1,
    )
    table.weight_loader(table.weight, codes)
    table.weight_loader(table.scale, scales)
    assert table.cumem is not None and table.cumem.handles == ()
    assert table.packed.data_ptr() == table.cumem.tensor.data_ptr()
    # Four page-sized chunks, all on the rank's own node.
    assert [node for _, node in driver.mapped_chunks()] == [0, 0, 0, 0]
    assert not os.listdir(engram.global_server_args_dict["engram_host_table_dir"])
    ids = torch.tensor([[0, _STRADDLE - 1, _STRADDLE, _ROWS - 1, -1, _ROWS]])
    torch.testing.assert_close(
        table(ids, query_shard=None),
        _expected_lookup(codes, scales, ids),
        rtol=0,
        atol=0,
    )


def test_cumem_table_mapping_outlives_the_module(file_chunks):
    driver = file_chunks(1 << 30, 0)
    codes, scales = _weights(19, 64)
    table = RowShardedEngramEmbedding(
        19,
        64,
        _mapping(0, 1, 1),
        "cpu",
        EngramHostAlloc("shared", "cumem", "writer"),
        1,
    )
    table.weight_loader(table.weight, codes)
    table.weight_loader(table.scale, scales)
    weight = table.weight.detach()
    del table
    gc.collect()
    # A surviving view keeps the mapping; reading it must not fault.
    assert not [event for event in driver.events if event[0] == "unmap"]
    assert torch.equal(weight.view(torch.uint8), codes.view(torch.uint8))
    del weight
    gc.collect()
    assert [event[0] for event in driver.events[-3:]] == ["unmap", "free", "release"]
    assert driver.all_released()


def test_cumem_mode_raises_and_auto_falls_back_without_a_driver(monkeypatch):
    # An NVIDIA host whose CUDA driver API cannot load.
    monkeypatch.setattr(host_memory, "platform_supported", lambda: True)
    monkeypatch.setattr(host_memory, "_driver", lambda: None)
    host_memory.probe_host_memory.cache_clear()
    mapping = _mapping(0, 1, 1)
    with pytest.raises(RuntimeError, match="needs an NVIDIA GPU"):
        RowShardedEngramEmbedding(
            19,
            64,
            mapping,
            "cpu",
            EngramHostAlloc("shared", "cumem", "writer"),
            1,
        )
    with _engram_warnings() as warnings:
        table = RowShardedEngramEmbedding(
            19, 64, mapping, "cpu", EngramHostAlloc("shared", "auto", "writer"), 1
        )
    assert table.cumem is None
    # The one warning gives the reason.
    assert len(warnings) == 1 and "falls back" in warnings[0]
    assert "needs an NVIDIA GPU" in warnings[0]
    codes, scales = _weights(19, 64)
    table.weight_loader(table.weight, codes)
    table.weight_loader(table.scale, scales)
    ids = torch.tensor([[0, 18, 19]])
    torch.testing.assert_close(
        table(ids, query_shard=None),
        _expected_lookup(codes, scales, ids),
        rtol=0,
        atol=0,
    )
    host_memory.probe_host_memory.cache_clear()


def test_mmap_sharded_and_non_nvidia_tables_never_touch_the_driver(monkeypatch):
    def no_driver():
        raise AssertionError("this table must not use host-NUMA cuMem")

    monkeypatch.setattr(host_memory, "_driver", no_driver)
    host_memory.probe_host_memory.cache_clear()
    for nvidia, layout, mode in (
        (True, "shared", "mmap"),
        (True, "sharded", "auto"),
        # Off NVIDIA, auto keeps mmap without a probe, a collective or a warning.
        (False, "shared", "auto"),
    ):
        monkeypatch.setattr(
            host_memory, "platform_supported", lambda supported=nvidia: supported
        )
        with _engram_warnings() as warnings:
            table = RowShardedEngramEmbedding(
                19,
                64,
                _mapping(0, 1, 1),
                "cpu",
                EngramHostAlloc(layout, mode, "interleave"),
                1,
            )
        assert table.cumem is None and not warnings
    with pytest.raises(ValueError, match="shared layout"):
        EngramHostAlloc("sharded", "cumem", "writer")
    with pytest.raises(ValueError, match="shared or sharded"):
        EngramHostAlloc("gpu", "mmap", "writer")
    with pytest.raises(ValueError, match="auto, cumem or mmap"):
        EngramHostAlloc("shared", "hugetlb", "writer")
    with pytest.raises(ValueError, match="interleave or writer"):
        EngramHostAlloc("shared", "auto", "local")
    host_memory.probe_host_memory.cache_clear()


@pytest.mark.parametrize("stage", ["before", "during"])
def test_cumem_table_keeps_the_numa_reserve_and_says_why_it_falls_back(
    file_chunks, monkeypatch, stage
):
    """Creation stops before a node drops below 5% of its memory: up front when
    the table cannot fit, or after a chunk when other allocations shrank the
    node meanwhile. Either way nothing stays allocated and the warning shows
    the measured memory."""
    monkeypatch.setattr(engram, "_CUMEM_CHUNK_BYTES", _PAGE)
    # The node's reserve, rounded up to the kB that meminfo counts in.
    reserve = -(-int((1 << 30) * engram._CUMEM_NUMA_RESERVE) // 1024) * 1024

    def install():
        # _ROWS rows pack into four one-page chunks. "during": each page
        # created also loses two pages to other allocations, so the third
        # chunk crosses (the first probe's granule costs two pages as well).
        if stage == "before":
            return file_chunks(reserve + 2 * _PAGE, 0)
        return file_chunks(reserve + 8 * _PAGE, 2 * _PAGE)

    driver = install()
    expected = "would leave less" if stage == "before" else "fell below"
    with _engram_warnings() as warnings:
        table = RowShardedEngramEmbedding(
            _ROWS,
            64,
            _mapping(0, 1, 1),
            "cpu",
            EngramHostAlloc("shared", "auto", "writer"),
            1,
        )
    assert table.cumem is None
    assert len(warnings) == 1 and expected in warnings[0]
    assert "GiB available" in warnings[0] and "reserve" in warnings[0]
    assert not driver.mapped_chunks() and driver.all_released()
    creates = [event for event in driver.events if event[0] == "create"]
    # The probe's granule, then nothing ("before") or three chunks ("during").
    assert len(creates) == (1 if stage == "before" else 4)
    install()
    with pytest.raises(RuntimeError, match=expected):
        RowShardedEngramEmbedding(
            _ROWS,
            64,
            _mapping(0, 1, 1),
            "cpu",
            EngramHostAlloc("shared", "cumem", "writer"),
            1,
        )


def _cumem_rank(rank: int, directory: Path, scenario: str) -> None:
    """One of four gloo ranks building a shared cuMem table on CPU.

    one_host: rank 0 creates, ranks 1-3 import. two_hosts: ranks 0-1 and 2-3
    are two hosts, each with its own writer and table. import_fails: rank 2
    cannot import, so every rank falls back to the shared mmap file.
    probe_fails_two_writers: rank 3 cannot export FABRIC handles, and ranks 0
    and 2 both write the one host's table, so every rank falls back before
    any table memory is created. Only rank 0 warns about a fallback.
    """
    from tokenspeed.runtime.utils.env import global_server_args_dict

    # These ranks stand in for GPU-less hosts: on a GPU runner the fallback
    # scenarios would otherwise cudaHostRegister the shared file from four
    # processes on one GPU. GPU registration of the shared file has its own
    # test (test_cuda_shared_file_host_table_is_registered_and_gathers).
    torch.cuda.is_available = lambda: False
    per_host = 2 if scenario == "two_hosts" else 4
    host = rank // per_host
    falls_back = scenario in ("import_fails", "probe_fails_two_writers")
    # With two writers, ranks 0 and 2 of the one host both get LOCAL_RANK 0.
    local_ranks = 2 if scenario == "probe_fails_two_writers" else per_host
    os.environ["LOCAL_RANK"] = str(rank % local_ranks)
    dist.init_process_group(
        "gloo",
        init_method=(directory / "rendezvous").as_uri(),
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        # Each rank reads its own copy of the fake node memory.
        meminfo = directory / f"nodes-{rank}"
        driver = _FileChunkDriver(
            directory / f"chunks-{host}",
            meminfo,
            # GPUs 0-1 sit on NUMA node 0, GPUs 2-3 on node 1.
            rank // 2,
            scenario == "probe_fails_two_writers" and rank == 3,
            scenario == "import_fails" and rank == 2,
            0,
        )
        host_memory.platform_supported = lambda: True
        host_memory._driver = lambda: driver
        host_memory._NODE_ROOT = meminfo
        engram.host_identity = lambda: 1000 + host
        engram._CUMEM_CHUNK_BYTES = _PAGE
        global_server_args_dict["engram_host_table_dir"] = str(directory / "shm")
        numa = "writer" if scenario == "two_hosts" else "interleave"
        with _engram_warnings() as warnings:
            table = RowShardedEngramEmbedding(
                _ROWS,
                64,
                _mapping(rank, 1, 4),
                "cpu",
                EngramHostAlloc("shared", "auto", numa),
                1,
            )
        # One warning for the whole job, with every rank's reason.
        assert len(warnings) == int(falls_back and rank == 0), warnings
        path = str(directory / "table.safetensors")
        with safe_open(path, framework="pt", device="cpu") as handle:
            table.load_sharded("weight", handle.get_slice("weight"), 64)
            table.load_sharded("scale", handle.get_slice("scale"), 64)
        dist.barrier()
        codes, scales = _weights(_ROWS, 64)
        assert torch.equal(table.weight.view(torch.uint8), codes.view(torch.uint8))
        assert torch.equal(table.scale, scales)
        ids = torch.tensor([[0, _STRADDLE - 1, _STRADDLE, _ROWS - 1, -1, _ROWS]])
        torch.testing.assert_close(
            table(ids, query_shard=None),
            _expected_lookup(codes, scales, ids),
            rtol=0,
            atol=0,
        )
        chunks = [None] * 4
        dist.all_gather_object(chunks, driver.mapped_chunks())
        if scenario == "import_fails":
            assert table.cumem is None and driver.all_released()
            assert chunks[2] == [] and all(len(c) == 4 for c in chunks[:2] + chunks[3:])
            if rank == 0:
                assert "rank 2: RuntimeError: cuMemImport" in warnings[0]
        elif scenario == "probe_fails_two_writers":
            assert table.cumem is None and driver.all_released()
            # Each rank created only its probe's granule, and mapped nothing.
            assert [event[0] for event in driver.events].count("create") == 1
            assert chunks == [[]] * 4
            if rank == 0:
                assert "rank 3: RuntimeError: cuMemExport" in warnings[0]
                assert "a host has 2 writer ranks instead of one" in warnings[0]
        else:
            assert table.cumem is not None
            assert not os.listdir(directory / "shm")
            hosts = [chunks[:2], chunks[2:]] if per_host == 2 else [chunks]
            for host_chunks in hosts:
                assert all(c == host_chunks[0] for c in host_chunks)
            if scenario == "one_host":
                # Chunks alternate over the NUMA nodes of the host's GPUs.
                assert [node for _, node in chunks[0]] == [0, 1, 0, 1]
            else:
                # Each writer keeps its host's table on its own GPU's node.
                assert [node for _, node in chunks[0]] == [0] * 4
                assert [node for _, node in chunks[2]] == [1] * 4
                assert not {f for f, _ in chunks[0]} & {f for f, _ in chunks[2]}
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "scenario", ["one_host", "two_hosts", "import_fails", "probe_fails_two_writers"]
)
def test_ranks_share_one_cumem_table_per_host_or_fall_back_together(tmp_path, scenario):
    codes, scales = _weights(_ROWS, 64)
    save_file(
        {"weight": codes, "scale": scales.view(torch.float8_e8m0fnu)},
        str(tmp_path / "table.safetensors"),
        metadata=None,
    )
    (tmp_path / "shm").mkdir()
    for rank in range(4):
        for node in (0, 1):
            _write_meminfo(tmp_path / f"nodes-{rank}", node, 1 << 30, 1 << 30)
    mp.spawn(_cumem_rank, args=(tmp_path, scenario), nprocs=4, join=True)


def test_torchrun_ranks_share_a_cumem_host_table(monkeypatch):
    """Four GPU ranks map one host-NUMA cuMem table through FABRIC handles.

    The writer creates it in chunks alternating over the GPUs' NUMA nodes and
    loads it; the others import it. Every rank's CPU view holds the writer's
    bytes, and every GPU gathers rows across chunk boundaries, as BF16 and as
    wkv's MXFP8 input, bit for bit.
    """
    from tokenspeed_kernel.ops.embedding import host_gather

    if int(os.environ.get("WORLD_SIZE", "1")) != 4:
        pytest.skip("launch with torchrun --nproc_per_node=4")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    # 2 MiB chunks: the 4.6 MB table spans three, and rows 31775 and 63550
    # straddle their boundaries.
    monkeypatch.setattr(engram, "_CUMEM_CHUNK_BYTES", 2 << 20)
    dist.init_process_group(
        "gloo",
        init_method="env://",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=120),
    )
    try:
        # FABRIC support is a property of the host: skip on every rank.
        errors = [None] * 4
        dist.all_gather_object(errors, host_memory.probe_host_memory(local_rank, True))
        if any(errors):
            pytest.skip(f"FABRIC host memory unavailable: {errors}")
        rows = 70000
        codes, scales = _weights(rows, 64)
        table = RowShardedEngramEmbedding(
            rows,
            64,
            _mapping(rank, 1, 4),
            device,
            EngramHostAlloc("shared", "cumem", "interleave"),
            1,
        )
        assert table.cumem is not None
        # Only the writer holds FABRIC handles; the others imported them.
        assert bool(table.cumem.handles) == (local_rank == 0)
        nodes = sorted({host_memory.host_numa_node(index) for index in range(4)})
        placement = [node for _, _, node in table.cumem.chunks]
        assert placement == [
            nodes[index % len(nodes)] for index in range(len(placement))
        ]
        if local_rank == 0:
            table.weight_loader(table.weight, codes)
            table.weight_loader(table.scale, scales)
        dist.barrier()
        packed = torch.cat([codes.view(torch.uint8), scales], dim=1)
        assert torch.equal(table.packed, packed)
        ids = torch.tensor(
            [[0, 31774, 31775, 31776, 63550, rows - 1, -1, rows]], device=device
        )
        torch.testing.assert_close(
            table(ids, query_shard=None),
            _expected_lookup(codes, scales, ids.cpu()).to(device),
            rtol=0,
            atol=0,
        )
        expected = host_gather.mxfp8_row_gather(
            packed.to(device), ids, None, None, scale_layout="canonical"
        )
        for actual, reference in zip(
            table.mxfp8_rows(ids, scale_layout="canonical"), expected, strict=True
        ):
            assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_aligned_row_boundaries():
    # Six-byte rows align every four rows: one empty owner and a partial final block.
    bounds = engram.aligned_row_boundaries(11, 6, size=4, granularity=8)
    assert bounds == (0, 0, 4, 8, 11)


@pytest.mark.parametrize("tokens", [0, 3, 8192])
def test_ascend_mapped_host_engram_rows(tokens):
    pytest.importorskip("torch_npu")
    if not engram.current_platform().is_ascend_950:
        pytest.skip("requires Ascend 950 mapped host memory")
    table = RowShardedEngramEmbedding(
        259,
        64,
        _mapping(0, 1, 1),
        torch.device("npu"),
        EngramHostAlloc("shared", "mmap", "interleave"),
        1,
    )
    row = torch.arange(259)[:, None]
    weight = ((row + torch.arange(64)) % 13 - 6).to(torch.float8_e4m3fn)
    scales = (124 + (row + torch.arange(2)) % 5).byte()
    table.weight_loader(table.weight, weight)
    table.weight_loader(table.scale, scales)
    # Four hash columns; repeat IDs on opposite sides of gather program boundaries.
    ids = ((torch.arange(tokens * 4).view(tokens, 4) * 53) % 263) - 2
    for sign in (1, -1):
        table.weight_loader(table.weight, (weight.float() * sign).to(weight.dtype))
        expected = (
            (
                weight.float().unflatten(-1, (-1, 32))
                * sign
                * scales.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
            )
            .flatten(1)
            .bfloat16()
        )
        result = table(ids.npu(), query_shard=None).cpu()
        wanted = expected[ids.clamp(0, 258)].masked_fill(
            ((ids < 0) | (ids >= 259)).unsqueeze(-1), 0
        )
        torch.testing.assert_close(result, wanted, rtol=0, atol=0)


def _ascend_shared_host_table_worker(rank, directory):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    torch.npu.set_device(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    global_server_args_dict["engram_host_table_dir"] = str(directory)
    dist.init_process_group(
        "gloo",
        init_method=(directory / "rendezvous").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=90),
    )
    try:
        table = RowShardedEngramEmbedding(
            259,
            64,
            _mapping(rank, 1, 2),
            torch.device("npu", rank),
            EngramHostAlloc("shared", "mmap", "interleave"),
            1,
        )
        ids = torch.tensor([[258, 127, rank, -1]])
        for value in (1, 2):
            if rank == 0:
                weight = (
                    (torch.arange(259) % 7 + value)[:, None]
                    .expand(-1, 64)
                    .to(torch.float8_e4m3fn)
                )
                table.weight_loader(table.weight, weight)
                table.weight_loader(
                    table.scale, torch.full((259, 2), 128, dtype=torch.uint8)
                )
            dist.barrier()
            expected = ((ids % 7 + value) * 2).masked_fill(ids < 0, 0)
            torch.testing.assert_close(
                table(ids.npu(), query_shard=None).cpu(),
                expected[:, :, None].expand(-1, -1, 64).bfloat16(),
                rtol=0,
                atol=0,
            )
            dist.barrier()
        del table
    finally:
        dist.destroy_process_group()


def test_ascend_two_ranks_read_one_host_engram(tmp_path):
    pytest.importorskip("torch_npu")
    if not engram.current_platform().is_ascend_950 or torch.npu.device_count() < 2:
        pytest.skip("requires two Ascend 950 devices")
    mp.spawn(_ascend_shared_host_table_worker, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_engram_forward_optional_out_matches_out_of_place(device):
    """Verify DeepseekV41Engram optional out matches out-of-place bitwise.

    Tests out=None (non-mutating), explicit disjoint out, and in-place
    out=hidden_states on both CPU and CUDA when available.
    """
    torch.manual_seed(301)
    cfg = _config()
    module = DeepseekV41Engram(
        cfg,
        1,
        _mapping(0, 1, 1),
        None,
        "model.layers.1.engram",
        device,
        None,
    )
    codes, scales = _weights(72, 32)
    module.embed.weight_loader(module.embed.weight, codes)
    module.embed.weight_loader(module.embed.scale, scales)
    module.wkv.weight.data.copy_(torch.randn(160, 192) * 0.03)
    module.q_weight.data.copy_(torch.randn(4, 32))
    module.k_weight.data.copy_(torch.randn(4, 32))
    hidden = torch.randn(
        5, cfg.hc_mult, cfg.hidden_size, dtype=torch.bfloat16, device=device
    )
    ids = torch.randint(0, 72, (5, 6), device=device)
    mask = torch.tensor([True, False, True, False, True], device=device)
    orig = hidden.clone()

    expected = module(hidden, ids, mask, query_shard=None)
    assert torch.equal(hidden, orig)
    assert torch.isfinite(expected).all()
    assert not torch.equal(expected[mask], orig[mask])
    assert torch.equal(
        expected[~mask].view(torch.uint16), orig[~mask].view(torch.uint16)
    )

    disjoint = torch.empty_like(hidden)
    got_disjoint = module(hidden, ids, mask, query_shard=None, out=disjoint)
    assert got_disjoint is disjoint
    assert torch.equal(got_disjoint.view(torch.uint16), expected.view(torch.uint16))

    in_place = orig.clone()
    got_inplace = module(in_place, ids, mask, query_shard=None, out=in_place)
    assert got_inplace is in_place
    assert torch.equal(got_inplace.view(torch.uint16), expected.view(torch.uint16))
    assert torch.equal(
        in_place[~mask].view(torch.uint16), orig[~mask].view(torch.uint16)
    )
