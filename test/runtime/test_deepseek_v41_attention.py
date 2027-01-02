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

"""Attention projection fusion, shared FP8 inputs and stream ordering."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from test.runtime.test_deepseek_v41_cache import R1, R2, SWA, _extend
from test.runtime.test_deepseek_v41_fused_decode import (
    _assert_bitwise,
    _index_source_attention,
    _load_decode_projections,
    _load_indexer_q_projection,
    _load_q_projection,
    _mixed_context,
    _random_codes,
    _real_backend,
    _require_fused_cuda,
    _seed_ratio2_cache,
    _supported_config,
)
from test.runtime.test_deepseek_v41_fused_decode import (
    pdl_for_fp8_gemm as pdl_for_fp8_gemm,
)
from test.runtime.test_deepseek_v41_model import (
    _Backend,
    _config,
    _ctx,
    _initialize,
    _mapping,
    _quant,
)
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41.triton import pack_index_inputs
from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from torch import nn

from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    active_forward,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
    V41DecoderView,
)
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.linear import LinearBase
from tokenspeed.runtime.models import deepseek_v41 as v41
from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM
from tokenspeed.runtime.models.deepseek_v41 import (
    DeepseekV41Attention,
    v41_mxfp8_config,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=45, suite="runtime-1gpu")

requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="requires a Blackwell GPU",
)


class _Projection(nn.Module):
    """Use dense test weights without distributed or quantized linear setup."""

    def __init__(self, input_size, output_size, dtype, quant_config, prefix):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=dtype) * 0.1
        )

    def forward(self, x, block_scale, output_dtype):
        return F.linear(x, self.weight), None


def _make_indexer(monkeypatch, device, head_dim, heads, compress_ratio):
    torch.manual_seed(123)
    monkeypatch.setattr(v41, "_replicated", _Projection)
    config = SimpleNamespace(
        index_n_heads=heads,
        index_head_dim=head_dim,
        q_lora_rank=16,
        hidden_size=32,
        head_dim=512,
        rms_norm_eps=1e-6,
        qk_rope_head_dim=min(64, head_dim),
        rope_theta=10000.0,
        compress_rope_theta=1000000.0,
        max_position_embeddings=4096,
        rope_scaling={
            "original_max_position_embeddings": 128,
            "factor": 4.0,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    )
    indexer = v41.DeepseekV41Indexer(
        config, SimpleNamespace(), True, None, "indexer"
    ).to(device)
    with torch.no_grad():
        indexer.k_norm.weight.normal_(1.0, 0.2)
    rotary = v41.DeepseekV41RotaryEmbedding(config, compress_ratio).to(device)
    return indexer, rotary


def _indexer_inputs(tokens, device):
    x = torch.randn(tokens, 32, device=device, dtype=torch.bfloat16)
    qr = torch.randn(tokens, 16, device=device, dtype=torch.bfloat16)
    latent = torch.randn(tokens, 512, device=device, dtype=torch.bfloat16)
    positions = torch.arange(tokens, device=device, dtype=torch.int64) * 17 - 1
    return x, qr, latent, positions


def _reference_indexer(indexer, rotary, x, qr, latent, positions):
    q, _ = indexer.wq_b(qr, block_scale=None, output_dtype=None)
    q = rotary.apply_owned(
        q.unflatten(-1, (indexer.n_local_heads, indexer.head_dim)), positions, False
    )
    weights, _ = indexer.weights_proj(x, block_scale=None, output_dtype=None)
    key, _ = indexer.wk(latent, block_scale=None, output_dtype=None)
    key = rotary.apply_owned(v41._attention_norm(key, indexer.k_norm), positions, False)
    return q, weights * indexer.scale, key


def _assert_indexer_outputs(actual, expected):
    q, weights, key = actual
    assert q.dtype == weights.dtype == key.dtype == torch.bfloat16
    torch.testing.assert_close(q, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(weights, expected[1], rtol=0, atol=0)
    torch.testing.assert_close(key, expected[2], rtol=1e-2, atol=8e-3)


def _consume_indexer_inputs(query, weights, key, positions, slots, cache):
    assert isinstance(query, dsv41.IndexQueryInput)
    assert isinstance(key, dsv41.IndexKeyInput)
    packed, scaled_weights = dsv41.index_query_rope_quant(
        query.values,
        weights,
        query.positions,
        query.cos_sin_cache,
        query.weight_scale,
        torch.bfloat16,
    )
    dsv41.index_key_norm_rope_scatter(
        key.values,
        key.norm_weight,
        positions,
        key.cos_sin_cache,
        key.norm_eps,
        cache,
        slots,
    )
    return *packed, scaled_weights, cache


def _reference_packed_indexer(indexer, rotary, x, qr, latent, positions, slots):
    q, weights, reference_key = _reference_indexer(
        indexer, rotary, x, qr, latent, positions
    )
    packed, scaled_weights = pack_index_inputs(q, weights, torch.bfloat16)
    projected_key, _ = indexer.wk(latent, block_scale=None, output_dtype=None)
    key = dsv41.index_key_norm_rope(
        projected_key,
        indexer.k_norm.weight,
        positions,
        rotary.cos_sin_cache,
        indexer.k_norm.variance_epsilon,
    )
    # RMS reductions can differ by one BF16 ULP from Torch. Compare the
    # packed cache byte-for-byte with the original kernel sequence.
    torch.testing.assert_close(key, reference_key, rtol=1e-2, atol=8e-3)
    cache = torch.full((1, 64, 68), 0xA7, device=x.device, dtype=torch.uint8)
    dsv41.cache_scatter(key, cache, slots, "index")
    return *packed, scaled_weights, cache


@requires_blackwell
@pytest.mark.parametrize("tokens", [0, 1, 17])
@pytest.mark.parametrize("compress_ratio", [0, 1])
@torch.inference_mode()
def test_indexer_fused_forward_and_key(monkeypatch, tokens, compress_ratio):
    indexer, rotary = _make_indexer(monkeypatch, "cuda", 128, 32, compress_ratio)
    x, qr, latent, positions = _indexer_inputs(tokens, "cuda")
    before = [tensor.clone() for tensor in (x, qr, latent, positions)]
    slots = torch.arange(tokens, device="cuda")
    cache = torch.full((1, 64, 68), 0xA7, device="cuda", dtype=torch.uint8)
    expected = _reference_packed_indexer(
        indexer, rotary, x, qr, latent, positions, slots
    )
    q, weights = indexer(
        x, qr, None, positions, rotary, precomputed_weights=None, defer_rope=True
    )
    key = indexer.key(latent, positions, rotary)
    assert isinstance(q, dsv41.IndexQueryInput)
    assert isinstance(key, dsv41.IndexKeyInput)
    assert q.values.shape == (tokens, 32, 128)
    assert weights.shape == (tokens, 32)
    assert key.values.shape == (tokens, 128)
    actual = _consume_indexer_inputs(q, weights, key, positions, slots, cache)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for original, saved in zip((x, qr, latent, positions), before, strict=True):
        torch.testing.assert_close(original, saved, rtol=0, atol=0)


@requires_blackwell
@torch.inference_mode()
def test_indexer_fused_graph_refreshes_inputs_and_positions(monkeypatch):
    indexer, rotary = _make_indexer(monkeypatch, "cuda", 128, 32, 1)
    x, qr, latent, positions = _indexer_inputs(4, "cuda")
    slots = torch.arange(4, device="cuda")
    cache = torch.full((1, 64, 68), 0xA7, device="cuda", dtype=torch.uint8)

    def run():
        q, weights = indexer(
            x, qr, None, positions, rotary, precomputed_weights=None, defer_rope=True
        )
        key = indexer.key(latent, positions, rotary)
        return _consume_indexer_inputs(q, weights, key, positions, slots, cache)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run()
    torch.cuda.current_stream().wait_stream(stream)
    addresses = [tensor.data_ptr() for tensor in actual]
    for row_positions in ([0, 31, 127, 4095], [-1, -2, -3, -4], [255, 511, 1023, 2047]):
        x.normal_()
        qr.normal_()
        latent.normal_()
        positions.copy_(torch.tensor(row_positions, device="cuda"))
        expected = _reference_packed_indexer(
            indexer, rotary, x, qr, latent, positions, slots
        )
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert [tensor.data_ptr() for tensor in actual] == addresses


@pytest.mark.parametrize(
    "device,head_dim,heads", [("cpu", 128, 32), ("cpu", 32, 4), ("cuda", 32, 4)]
)
@torch.inference_mode()
def test_indexer_cpu_and_small_geometry_keep_portable_path(
    monkeypatch, device, head_dim, heads
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA/ROCm")
    indexer, rotary = _make_indexer(monkeypatch, device, head_dim, heads, 1)
    x, qr, latent, positions = _indexer_inputs(3, device)
    expected = _reference_indexer(indexer, rotary, x, qr, latent, positions)
    q, weights = indexer(
        x, qr, None, positions, rotary, precomputed_weights=None, defer_rope=True
    )
    key = indexer.key(latent, positions, rotary)
    _assert_indexer_outputs((q, weights, key), expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell_plus,
    reason="requires Blackwell FP8 linears",
)
@pytest.mark.parametrize("case", ["shared", "unquantized", "narrowed"])
def test_attention_shares_q_quantization_only_with_compatible_indexer(
    monkeypatch, case
):
    torch.manual_seed(831)
    config = _config()
    config.q_lora_rank = 128
    config.index_head_dim = 64
    old_pdl = pdl_enabled()
    pdl_enabled(True)
    try:
        with torch.device("cuda"):
            attention = DeepseekV41Attention(
                config,
                _mapping(0, 1, 1),
                24,
                24 if case == "narrowed" else config.candidate_source_layer_id,
                v41_mxfp8_config(_quant()),
                "layers.24.attn",
                aux_stream=None,
            )
        _initialize(attention)
        for module in attention.modules():
            if isinstance(module, LinearBase):
                module.quant_method.process_weights_after_loading(module)
        index_linear = attention.indexer.wq_b
        if case == "unquantized":
            index_linear.weight.data = index_linear.weight.data.to(torch.bfloat16)
            index_linear.quant_method = UnquantizedLinearMethod()

        positions = torch.arange(6, device="cuda")
        requests = torch.zeros_like(positions)
        backend = _Backend(positions, requests)
        if case == "narrowed":
            keep = torch.tensor([1, 3, 5], device="cuda")
            query = SimpleNamespace(
                positions=positions[keep], request_indices=requests[keep]
            )
            backend = _Backend(
                positions, requests, V41DecoderView(query, None, (), keep, None)
            )
        x = torch.randn(6, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        ctx = _ctx(backend, 6, ForwardMode.EXTEND)
        received = []
        hook = index_linear.register_forward_pre_hook(
            lambda module, args: received.append(args[0])
        )
        method = index_linear.quant_method
        index_linear.quant_method = SimpleNamespace(apply=method.apply)
        expected = attention(positions, x, ctx, reduce_output=True)
        expected_index = backend.calls[-1][3:5]
        assert received[-1].dtype == torch.bfloat16
        index_linear.quant_method = method
        actual = attention(positions, x, ctx, reduce_output=True)
        # Narrowed rows select the shared codes after quantization.
        shared = received[-1].dtype == torch.float8_e4m3fn
        assert shared == (case in ("shared", "narrowed"))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual_index, reference_index in zip(
            backend.calls[-1][3:5], expected_index
        ):
            torch.testing.assert_close(actual_index, reference_index, rtol=0, atol=0)
        hook.remove()
    finally:
        pdl_enabled(old_pdl)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell_plus,
    reason="requires Blackwell FP8 linears",
)
def test_shared_q_decode_graph_replay_with_auxiliary_indexer(monkeypatch):
    torch.manual_seed(943)
    config = _config()
    config.q_lora_rank = 128
    config.index_head_dim = 64
    with torch.device("cuda"):
        attention = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            24,
            config.candidate_source_layer_id,
            v41_mxfp8_config(_quant()),
            "layers.24.attn",
            aux_stream=torch.cuda.Stream(),
        )
    _initialize(attention)
    for module in attention.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
    positions = torch.arange(6, device="cuda")
    backend = _Backend(positions, torch.zeros_like(positions))
    backend.sparse_topk = SimpleNamespace(
        decode=SimpleNamespace(
            logical_rows=torch.zeros((6, 1), device="cuda", dtype=torch.int32),
            lengths=torch.ones(6, device="cuda", dtype=torch.int32),
            candidates=None,
        )
    )
    selected = []

    def prepare(owner, q, weights, pos, requests, mode, group, *, projected_partition):
        assert projected_partition is None
        selected.append((q, weights))
        return q, weights

    backend.prepare_global_selection = prepare
    ctx = _ctx(backend, 6, ForwardMode.DECODE)
    x = torch.randn(6, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        attention(positions, x, ctx, reduce_output=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attention(positions, x, ctx, reduce_output=True)
    captured_index = selected[-1]
    index_linear = attention.indexer.wq_b
    index_linear.quant_method = SimpleNamespace(apply=index_linear.quant_method.apply)
    for factor in (0.0, 0.2, 2.0):
        x.normal_().mul_(factor)
        graph.replay()
        expected = attention(positions, x, ctx, reduce_output=True)
        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        for actual_index, expected_index in zip(captured_index, selected[-1]):
            torch.testing.assert_close(actual_index, expected_index, rtol=0, atol=0)


def _staged_kv_owner(layer_id, *, aux_stream=None):
    _require_fused_cuda()
    torch.manual_seed(220)
    config = _supported_config()
    config.index_n_heads, config.index_head_dim = 32, 128
    config.max_position_embeddings = 512
    with torch.device("cuda"):
        attn = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            layer_id,
            config.candidate_source_layer_id,
            v41_mxfp8_config(_quant()),
            f"layers.{layer_id}.attn",
            aux_stream=aux_stream,
        )
    _initialize(attn)
    _load_decode_projections(attn, seed=220)
    attn.prepare_fused_decode()
    assert attn.fused_q_weight is not None
    return attn, config.hidden_size


@requires_blackwell
@pytest.mark.usefixtures("pdl_for_fp8_gemm")
@torch.inference_mode()
def test_ratio2_prefill_replay_preserves_prefix_kv():
    attn, hidden_size = _staged_kv_owner(2, aux_stream=torch.cuda.Stream())
    backend, tables = _real_backend()
    reference, _ = _real_backend()
    capacity = 128  # One page of ratio-2 KV represents 128 input tokens.
    mode = ForwardMode.EXTEND
    # One nonzero per dot product makes the cache bytes comparable even when
    # eager projects the shorter input and the graph projects the full bucket.
    hidden = torch.eye(capacity, hidden_size, dtype=torch.bfloat16, device="cuda")
    nn.init.eye_(attn.indexer.wk.weight)
    positions = torch.arange(capacity, device="cuda")

    def staged(ctx):
        backend.prepare_prefill_stage(ctx, capacity, decoder=False)
        return attn(positions, hidden, ctx, reduce_output=True)

    _extend(backend, tables, [capacity], [0], [0], [capacity])
    ctx = _ctx(backend, capacity, mode)
    with active_forward(ctx), backend.prefill_graph_scope():
        staged(ctx)
        graph = BreakableCapture(
            run_segments_while_capturing=True,
            memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda"),
        )
        with graph:
            actual = staged(ctx)

    pool = backend.cache_pool
    pool.arena.buffer.zero_()
    reference.cache_pool.arena.buffer.zero_()

    def check(rows, prefix, replay):
        batch = ([rows], [prefix], [replay], [prefix + rows])
        meta = _extend(backend, tables, *batch)
        ref_meta = _extend(reference, tables, *batch)
        hidden.neg_()
        positions[:rows].copy_(meta.positions)
        with reference.prefill_graph_scope():
            expected = attn(
                ref_meta.positions,
                hidden[:rows],
                _ctx(reference, rows, mode),
                reduce_output=True,
            )
        with active_forward(_ctx(backend, rows, mode)), backend.prefill_graph_scope():
            graph.replay(valid_rows=rows)
        torch.testing.assert_close(actual[:rows], expected, rtol=0.02, atol=0.002)
        assert not actual[rows:].any()
        # Includes global KV, index K and the FP32 compressor tail.
        assert torch.equal(pool.arena.buffer, reference.cache_pool.arena.buffer)

    check(capacity, 0, 0)
    page = tables[R2][0, 0].item()
    prefix_kv = (pool.global_kv(2)[page], pool.index_k(2)[page])
    saved = tuple(field.clone() for field in prefix_kv)
    tables[SWA][0, 2] = tables[SWA][0, 0]  # Wrap the SWA cache after 128 tokens.
    check(9, 125, 3)  # Reuse the first page and write new pairs in the next.
    torch.testing.assert_close(prefix_kv, saved, rtol=0, atol=0)

    # Query 134 still needs row 7 when row 135 overwrites its SWA slot.
    slot = tables[SWA][0, :1].long() * 64 + 7
    old_row = dsv41.cache_gather(pool.swa(2), slot, backend.swa_format, None)
    check(2, 134, 0)
    assert torch.equal(backend.prefill_stage.prefix[:1], old_row)


@requires_blackwell
@pytest.mark.usefixtures("pdl_for_fp8_gemm")
@torch.inference_mode()
def test_ced_source_replay_matches_eager_across_narrowing():
    source_layer = 20
    attn, hidden_size = _staged_kv_owner(source_layer)

    backend, tables = _real_backend(max_bs=2)
    pool = backend.cache_pool
    hidden = torch.randn(160, hidden_size, dtype=torch.bfloat16, device="cuda")
    decoder_hidden = hidden.new_zeros((144, hidden_size))
    decoder_positions = torch.zeros(
        decoder_hidden.shape[0], dtype=torch.int64, device="cuda"
    )
    pages = tables[R1].long()
    pages = pages[pages > 0].unique()

    def source_kv():
        # SWA can write other parts of the shared arena during decoder replay.
        return pool.global_kv(source_layer)[pages], pool.index_k(source_layer)[pages]

    def extend(rows, prompt_len):
        meta = _extend(backend, tables, [rows], [0], [0], [prompt_len])
        ctx = _ctx(backend, rows, ForwardMode.EXTEND)
        ctx.output_layout = ForwardOutputLayout(1, int(rows == prompt_len), 0, 1)
        return meta, ctx

    def encode(ctx):
        backend.prepare_prefill_stage(ctx, hidden.shape[0], decoder=False)
        attn.write_prefill_kv(hidden, ctx)

    def land():
        view = backend.decoder_view()
        rows = view.metadata.positions.numel()
        retained = hidden[:rows] if view.keep_rows is None else hidden[view.keep_rows]
        decoder_hidden[:rows].copy_(retained)
        decoder_hidden[rows:].zero_()
        decoder_positions[:rows].copy_(view.metadata.positions)
        decoder_positions[rows:].zero_()
        return rows

    def decode(ctx):
        backend.prepare_prefill_stage(ctx, decoder_hidden.shape[0], decoder=True)
        return attn(
            decoder_positions,
            decoder_hidden,
            ctx,
            reduce_output=True,
            decoder_view=backend.decoder_view(),
        )

    # This history fits top-k. The mixed replay below needs the scored path.
    _, ctx = extend(3, 3)

    def unexpected_projection(module, args):
        pytest.fail("Short eager prefill projected index Q or head weights")

    with active_forward(ctx):
        encode(ctx)
        land()
        with (
            attn.indexer.wq_b.register_forward_pre_hook(unexpected_projection),
            attn.indexer.weights_proj.register_forward_pre_hook(unexpected_projection),
        ):
            decode(ctx)
        ctx.is_prefill_graph_dummy = True
        encoder = BreakableCapture(
            run_segments_while_capturing=True,
            memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda"),
        )
        with encoder:
            encode(ctx)
        land()
        decode(ctx)
        decoder = BreakableCapture(
            pool=encoder.pool,
            run_segments_while_capturing=True,
            memory_saver_adapter=encoder.memory_saver_adapter,
        )
        with decoder:
            output = decode(ctx)

    def check_replay(meta, ctx, expected_rows):
        live = meta.positions.numel()
        hidden.normal_()
        pool.arena.buffer.zero_()
        with backend.prefill_graph_scope():
            expected = attn(meta.positions, hidden[:live], ctx, reduce_output=True)
        expected_kv = source_kv()
        pool.arena.buffer.zero_()
        with active_forward(ctx), backend.prefill_graph_scope():
            encoder.replay(valid_rows=live)
            torch.testing.assert_close(source_kv(), expected_kv, rtol=0, atol=0)
            rows = land()
            assert rows == expected_rows
            decoder.replay(valid_rows=rows)
        torch.testing.assert_close(
            output[:expected_rows], expected, rtol=0.02, atol=0.002
        )
        assert not torch.count_nonzero(output[expected_rows:])
        torch.testing.assert_close(source_kv(), expected_kv, rtol=0, atol=0)

    # Both batches write 160 source rows. Only the completed prompt and decode
    # request have a decoder tail. Equal encoder widths make the KV comparison exact.
    check_replay(*_mixed_context(backend, tables, 159), expected_rows=129)
    check_replay(*extend(160, 192), expected_rows=0)


@pytest.mark.parametrize("qcp_size", [1, 4])
@pytest.mark.parametrize("rank", [0, 1, 3])
def test_attention_projection_weights_follow_query_layout(qcp_size, rank):
    """QCP replicas compute complete head projections for their own rows."""
    from tokenspeed.runtime.distributed.mapping import Mapping

    config = _config()
    mapping = Mapping(
        rank=rank,
        world_size=4,
        attn_tp_size=4,
        attn_qcp_size=qcp_size,
        dense_tp_size=4,
        moe_tp_size=1,
        moe_ep_size=4,
    )
    with torch.device("cpu"):
        attention = DeepseekV41Attention(
            config, mapping, 0, 20, None, "layers.0.attn", aux_stream=None
        )
    torch.manual_seed(831)
    head_size = mapping.attn.head_tp_size
    head_rank = mapping.attn.head_tp_rank
    weights = {}
    for name, layer in (
        ("wq_b", attention.wq_b),
        ("wo_a", attention.wo_a),
        ("wo_b", attention.wo_b),
    ):
        full = (
            torch.randn(layer.output_size, layer.input_size, dtype=torch.bfloat16)
            * 0.03
        )
        layer.weight.weight_loader(layer.weight, full)
        weights[name] = full
        local = (
            full.chunk(head_size, dim=1)[head_rank]
            if name == "wo_b"
            else full.chunk(head_size, dim=0)[head_rank]
        )
        torch.testing.assert_close(layer.weight, local, rtol=0, atol=0)

    sink = torch.arange(config.num_attention_heads, dtype=torch.float32)
    attention.load_sink(attention.attn_sink, sink)
    torch.testing.assert_close(
        attention.attn_sink, sink.chunk(head_size)[head_rank], rtol=0, atol=0
    )
    query = torch.randn(3, config.q_lora_rank, dtype=torch.bfloat16)
    actual, _ = attention.wq_b(query, block_scale=None, output_dtype=None)
    expected = F.linear(query, weights["wq_b"].chunk(head_size, dim=0)[head_rank])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    latent = torch.randn(3, config.o_groups * config.o_lora_rank, dtype=torch.bfloat16)
    actual, _ = attention.wo_b(
        latent.chunk(head_size, dim=1)[head_rank].contiguous(), scale=None
    )
    expected = F.linear(
        latent.chunk(head_size, dim=1)[head_rank],
        weights["wo_b"].chunk(head_size, dim=1)[head_rank],
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("lengths", [[1], [7], [5, 2]])
@pytest.mark.parametrize("prefix", [0, 1])
def test_compressor_query_shards_preserve_pairs_and_tails(
    monkeypatch, ratio, lengths, prefix
):
    from test.runtime.test_deepseek_v41_cache import _backend, _extend, _tables

    from tokenspeed.runtime.distributed import comm_ops
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.layers.paged_attention import QueryShardGather

    torch.manual_seed(832)
    config = _config()
    config.head_dim = 512
    owner = 20 if ratio == 1 else 2
    compressor = v41.DeepseekV41Compressor(config, owner, "compressor")
    _initialize(compressor)
    x = torch.randn(sum(lengths), config.hidden_size, dtype=torch.bfloat16)
    prefixes = [prefix] + [0] * (len(lengths) - 1)
    prompts = [p + n for p, n in zip(prefixes, lengths)]
    reference = _backend("cpu", 2)
    meta = _extend(
        reference, _tables("cpu"), lengths, prefixes, [0] * len(lengths), prompts
    )
    initial_tail = None
    if ratio == 2:
        tail = reference.cache_pool.compressor_tail(owner)
        tail.normal_()
        initial_tail = tail.clone()
    expected = compressor(
        x,
        owner,
        meta.positions,
        meta.request_indices,
        reference,
        ForwardMode.EXTEND,
        key_rows=None,
    )
    projected = (
        F.linear(x, compressor.wkv.weight)
        if ratio == 1
        else F.linear(x.float(), compressor.wkv_wgate.weight.float())
    )
    for rank in range(4):
        backend = _backend("cpu", 2)
        local_meta = _extend(
            backend, _tables("cpu"), lengths, prefixes, [0] * len(lengths), prompts
        )
        if initial_tail is not None:
            backend.cache_pool.compressor_tail(owner).copy_(initial_tail)
        plan = QueryShardPlan.from_forward(
            total_tokens=sum(lengths),
            input_lengths=lengths,
            size=4,
            rank=rank,
            device="cpu",
        )
        calls = []

        def gather(value, group, counts, backend=None):
            # Only the unavailable process group is replaced: projection,
            # pair pooling and persistent tail updates execute real code.
            assert group == (0, 1, 2, 3)
            assert counts == list(plan.row_counts)
            assert value.dtype == torch.bfloat16
            torch.testing.assert_close(
                value.view(projected.dtype),
                projected[plan.local_row_ids],
                rtol=1e-5,
                atol=1e-6,
            )
            calls.append(value.shape[0])
            return plan.to_gather_order(projected).view(torch.bfloat16)

        monkeypatch.setattr(comm_ops, "token_all_gather", gather)
        actual = compressor(
            x[plan.local_row_ids],
            owner,
            local_meta.positions,
            local_meta.request_indices,
            backend,
            ForwardMode.EXTEND,
            key_rows=QueryShardGather(plan, (0, 1, 2, 3)),
        )
        assert calls == [plan.local_rows]
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        if ratio == 2:
            torch.testing.assert_close(
                backend.cache_pool.compressor_tail(owner),
                reference.cache_pool.compressor_tail(owner),
                rtol=0,
                atol=0,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("layer", [0, 2, 20])
@pytest.mark.parametrize("lengths", [[1, 2], [257, 3]])
@torch.inference_mode()
def test_attention_model_query_shards(monkeypatch, layer, lengths):
    from test.runtime.test_deepseek_v41_cache import _backend, _extend, _tables

    from tokenspeed.runtime.distributed import comm_ops
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.layers.attention.backends.specific import (
        deepseek_v41 as impl,
    )

    torch.manual_seed(835)
    config = _config()
    config.head_dim = 512
    # Keep the fused QKV slices 128-byte aligned, as in the production model.
    config.q_lora_rank = 64
    config.index_head_dim = 128
    config.qk_rope_head_dim = 64
    config.max_position_embeddings = 512
    with torch.device("cuda"):
        reference_attention = DeepseekV41Attention(
            config, _mapping(0, 1, 1), layer, 20, None, "attention", aux_stream=None
        )
    _initialize(reference_attention)
    total = sum(lengths)
    x = torch.randn(total, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    tables = _tables("cuda")
    reference = _backend("cuda", 2)

    def prepare(backend, plan=None):
        return _extend(
            backend, tables, lengths, [0, 0], [0, 0], lengths, query_shard=plan
        )

    meta = prepare(reference)
    before = reference.cache_pool.arena.buffer.clone()
    expected = reference_attention(
        meta.positions, x, _ctx(reference, total, ForwardMode.EXTEND), True
    )
    # The missing process group receives projections produced by the same real
    # operators as each rank; only their transport is replaced.
    compressor = reference_attention.compressor
    projected = None
    if compressor is not None:
        if compressor.ratio == 1:
            projected, _ = compressor.wkv(x, block_scale=None, output_dtype=None)
        else:
            projected = v41.dsv4_linear_fp32(
                x, compressor.wkv_wgate.weight, override=None, solution=None
            )
    qkv, _ = reference_attention.wq_a_wkv(x, block_scale=None, output_dtype=None)
    swa = qkv[:, config.q_lora_rank :]
    full_query_rows = v41._row_plan(
        layer, 20, _ctx(reference, total, ForwardMode.EXTEND)
    )
    if full_query_rows.keep_rows is not None:
        swa = swa[full_query_rows.keep_rows]
    if not (current_platform().is_blackwell or current_platform().is_cdna4):
        swa = v41._attention_norm(swa, reference_attention.kv_norm)
    outputs = []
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
        with torch.device("cuda"):
            attention = DeepseekV41Attention(
                config, mapping, layer, 20, None, "attention", aux_stream=None
            )
        attention.load_state_dict(reference_attention.state_dict())
        backend = _backend("cuda", 2)
        backend.cache_pool.arena.buffer.copy_(before)
        plan = QueryShardPlan.from_forward(
            total_tokens=total, input_lengths=lengths, size=4, rank=rank, device="cuda"
        )
        local_meta = prepare(backend, plan)
        ctx = _ctx(backend, total, ForwardMode.EXTEND)
        ctx.query_shard = plan
        row_plan = v41._row_plan(layer, 20, ctx)

        def gather_projection(payload, group, counts, backend=None):
            assert payload.dtype == torch.bfloat16
            assert counts == list(plan.row_counts)
            actual = payload.view(projected.dtype)
            torch.testing.assert_close(actual, projected[plan.local_row_ids])
            return plan.to_gather_order(projected).view(torch.bfloat16)

        def gather_swa(value, group, counts):
            query_plan = row_plan.query_shard
            assert counts == list(query_plan.row_counts)
            torch.testing.assert_close(value, swa[query_plan.local_row_ids])
            return query_plan.to_gather_order(swa)

        monkeypatch.setattr(comm_ops, "token_all_gather", gather_projection)
        monkeypatch.setattr(impl, "token_all_gather", gather_swa)
        outputs.append(
            attention(
                local_meta.positions[plan.local_row_ids],
                x[plan.local_row_ids],
                ctx,
                True,
            )
        )
        torch.testing.assert_close(
            backend.cache_pool.arena.buffer,
            reference.cache_pool.arena.buffer,
            rtol=0,
            atol=0,
        )
    # Sharding changes GEMM/attention shapes and can change BF16 rounding.
    # Cache bytes above must still match exactly; floating outputs need not.
    actual = row_plan.query_shard.to_span_order(torch.cat(outputs))
    torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1e-4)
    relative_rms = (actual.float() - expected.float()).norm() / (
        expected.float().norm().clamp_min(1e-12)
    )
    assert relative_rms < 1e-3, relative_rms.item()


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("release", [False, True], ids=["reload", "release_resume"])
def test_dense_projection_scale_reload_replays_gemm(release, monkeypatch):
    from tokenspeed_kernel.ops.gemm import (
        fp8_projection,
        quantize_grouped_fp8_projection_input,
    )

    from tokenspeed.runtime.utils.env import global_server_args_dict

    if release:
        if os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1":
            pytest.skip("requires an exclusively assigned Ascend memory saver")
        pytest.importorskip("torch_npu_memory_saver")
    monkeypatch.setitem(global_server_args_dict, "enable_memory_saver", release)
    config = _config()
    # The joint Q/KV projection requires N % 64 == 0 on Ascend.
    config.q_lora_rank = 64
    with torch.device("npu"):
        attn = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            0,
            20,
            v41_mxfp8_config(_quant()),
            "layers.0.attn",
            aux_stream=None,
        )
    layer = attn.wq_a_wkv
    method = layer.quant_method
    saver = TorchMemorySaverAdapter.create(release, device="npu")
    with torch.no_grad():
        layer.weight.fill_(1)
        layer.weight_scale_inv.fill_(127)
        # Mirror WeightLoader's outer region during the initial post-load hook.
        # A second nested allocation scope fails on NPU memory saver.
        with saver.region(tag="weights", enable_cpu_backup=True):
            method.prepare_weight_scales(layer)
        cached = method.projection_weight_scales
        rows, width = layer.weight.shape
        assert cached.stride() == (1, rows)
        address = cached.data_ptr()
        x = torch.ones((3, 1, width), dtype=torch.bfloat16, device="npu")
        codes, sf = quantize_grouped_fp8_projection_input(x)
        codes, sf = codes.squeeze(1), sf.squeeze(1)

        def project():
            return fp8_projection(
                codes, sf, layer.weight, cached, None, plan=method.fp8_projection_plan
            )

        project()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = project()
        try:
            for exponent in (126, 128):
                layer.weight_scale_inv.data = torch.full_like(
                    layer.weight_scale_inv, exponent
                )
                method.prepare_weight_scales(layer)
                assert method.projection_weight_scales.data_ptr() == address
                if release:
                    torch.npu.synchronize()
                    saver.pause("weights")
                    (region,) = (
                        block
                        for block in saver.stats()["blocks"]
                        if 0 <= address - int(block["ptr"], 16) < block["aligned_bytes"]
                    )
                    assert region["backup_valid"] and not region["physical_live"]
                    saver.resume("weights")
                graph.replay()
                expected = torch.full(
                    (3, rows), width * 2.0 ** (exponent - 127), dtype=torch.bfloat16
                )
                torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
        finally:
            if release:
                saver.resume()


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("layer_id", [0, 24])
def test_standalone_query_refreshes_scales_without_a_joint_projection(layer_id):
    config = _config()
    config.q_lora_rank = 128
    with torch.device("npu"):
        attn = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            layer_id,
            20,
            v41_mxfp8_config(_quant()),
            f"layers.{layer_id}.attn",
            aux_stream=None,
        )
    # Layer 0 has no indexer. Layer 24's index projection is still unprepared.
    main = attn.wq_b
    method = main.quant_method
    latent = torch.ones((3, config.q_lora_rank), dtype=torch.bfloat16, device="npu")
    with torch.no_grad():
        main.weight.copy_(torch.ones(main.weight.shape).to(torch.float8_e4m3fn))
        main.weight_scale_inv.fill_(127)
        method.prepare_weight_scales(main)
        scales = method.projection_weight_scales
        assert scales.stride() == (1, main.weight.shape[0])
        attn.prepare_joint_query()
        assert attn.joint_q_weight is None and attn.joint_q_scales is None
        for exponent in (125, 128):
            main.weight_scale_inv.data = torch.full_like(
                main.weight_scale_inv, exponent
            )
            method.prepare_weight_scales(main)
            assert method.projection_weight_scales.data_ptr() == scales.data_ptr()
            projected, _ = main(latent, block_scale=None, output_dtype=None)
            expected = torch.full_like(
                projected, config.q_lora_rank * 2 ** (exponent - 127)
            )
            torch.testing.assert_close(projected.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
def test_joint_query_matches_independent_projections_after_weight_reload():
    from tokenspeed_kernel.ops.gemm import quantize_grouped_fp8_projection_input

    config = _config()
    config.q_lora_rank = 128
    with torch.device("npu"):
        attn = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            24,
            20,
            v41_mxfp8_config(_quant()),
            "layers.24.attn",
            aux_stream=None,
        )
    layers = (attn.wq_b, attn.indexer.wq_b)
    gen = torch.Generator(device="cpu").manual_seed(17)
    with torch.no_grad():
        for layer in layers:
            layer.weight.copy_(
                torch.randn(layer.weight.shape, generator=gen).to(torch.float8_e4m3fn)
            )
            layer.weight_scale_inv.fill_(126)
            layer.quant_method.prepare_weight_scales(layer)
        attn.prepare_joint_query()
        weight_ptr = attn.joint_q_weight.data_ptr()
        scale_ptr = attn.joint_q_scales.data_ptr()
        for exponent in (127, 125):
            # Simulate a loader replacing canonical storage on a later update.
            layers[0].weight_scale_inv.fill_(exponent + 1)
            layers[1].weight_scale_inv.data = torch.full_like(
                layers[1].weight_scale_inv, exponent
            )
            for layer in layers:
                layer.quant_method.prepare_weight_scales(layer)
            attn.prepare_joint_query()
            assert attn.joint_q_weight.data_ptr() == weight_ptr
            assert attn.joint_q_scales.data_ptr() == scale_ptr
            for rows in (0, 1, 37):
                latent = (
                    torch.randn((rows, config.q_lora_rank), generator=gen)
                    .bfloat16()
                    .npu()
                )
                main, index = attn._project_joint_query(latent)
                codes, scale = quantize_grouped_fp8_projection_input(
                    latent.unsqueeze(1)
                )
                prequantized = attn._project_joint_query(
                    codes.squeeze(1), scale.squeeze(1).view(torch.uint8)
                )
                for got, expected in zip(prequantized, (main, index), strict=True):
                    torch.testing.assert_close(
                        got.cpu(), expected.cpu(), rtol=0, atol=0
                    )
                for layer, combined in zip(layers, (main, index), strict=True):
                    expected, _ = layer(latent, block_scale=None, output_dtype=None)
                    torch.testing.assert_close(
                        combined.cpu(), expected.cpu(), rtol=0, atol=0
                    )

        # A rebuilt indexer with a different method cannot reuse a captured joint GEMM.
        layers[1].quant_method = UnquantizedLinearMethod()
        with pytest.raises(ValueError, match="joint Q projection layout changed"):
            attn.prepare_joint_query()


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
def test_joint_compressor_matches_separate_bf16_projections():
    config = _config()
    config.q_lora_rank = 128
    config.index_n_heads = 32
    with torch.device("npu"):
        attn = DeepseekV41Attention(
            config,
            _mapping(0, 1, 1),
            2,
            20,
            v41_mxfp8_config(_quant()),
            "layers.2.attn",
            aux_stream=None,
        )
    gen = torch.Generator(device="cpu").manual_seed(20)
    with torch.no_grad():
        for layer in (attn.wq_b, attn.indexer.wq_b):
            layer.weight_scale_inv.fill_(127)
            layer.quant_method.prepare_weight_scales(layer)
        attn.prepare_joint_query()
        layers = (attn.compressor.wkv_wgate, attn.indexer.weights_proj)
        weights = [
            torch.randn(layer.weight.shape, generator=gen).bfloat16()
            for layer in layers
        ]
        for layer, weight in zip(layers, weights, strict=True):
            layer.weight.copy_(weight)
        attn.prepare_joint_compressor()
        for rows in (0, 1, 37, 512):
            x = torch.randn((rows, config.hidden_size), generator=gen).bfloat16()
            content_gate, index_weight = attn._project_joint_compressor(x.npu())
            torch.testing.assert_close(
                content_gate.cpu(),
                x.float() @ weights[0].float().T,
                rtol=2e-5,
                atol=2e-5,
            )
            torch.testing.assert_close(
                index_weight.cpu(),
                (x.float() @ weights[1].float().T).bfloat16(),
                rtol=0,
                atol=0,
            )


@requires_blackwell
@torch.inference_mode()
def test_fused_grouped_output_projection_model_wiring(monkeypatch):
    """Verify V4.1 attention plans, warms, and dispatches fused wo_a/wo_b."""
    from tokenspeed_kernel.ops.gemm import (
        GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS,
        fp8_projection,
        grouped_fp8_output_projection_eligible,
        grouped_fp8_projection_quantize_fp8,
    )
    from tokenspeed_kernel.thirdparty.deepgemm import has_v41f_wv_o_proj

    from tokenspeed.runtime.utils.env import global_server_args_dict

    _require_fused_cuda()
    if not has_v41f_wv_o_proj():
        pytest.skip("requires deep_gemm._C.experimental.v41f_wv_o_proj")

    def build_full_geometry_attention(
        seed: int, *, prepare_fused: bool = True
    ) -> DeepseekV41Attention:
        torch.manual_seed(seed)
        config = _supported_config(groups=8, q_rank=128)
        config.o_lora_rank = 1024
        config.hidden_size = 5120
        with torch.device("cuda"):
            attn = DeepseekV41Attention(
                config,
                _mapping(0, 1, 1),
                1,
                config.num_hidden_layers,
                v41_mxfp8_config(_quant()),
                "layers.1.attn",
                aux_stream=None,
            )
        _initialize(attn)
        _load_decode_projections(attn, seed=seed)
        if prepare_fused:
            attn.prepare_fused_decode()
        return attn

    # Non-bitwise numerics plans, warms, and dispatches fused wo_a/wo_b.
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    attn = build_full_geometry_attention(seed=17)
    assert attn._fused_output_plan is not None

    fused_calls = 0
    real_fused_kernel = attn._fused_output_plan.kernel

    def _counting_fused_kernel(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return real_fused_kernel(*args, **kwargs)

    attn._fused_output_plan = replace(
        attn._fused_output_plan, kernel=_counting_fused_kernel
    )
    attn.warmup_output_projections(256)
    assert fused_calls == 1

    width = 4096
    words = width // 128
    # Exercise a sliced view with varied UE8M0 scales whose column stride
    # exceeds the 4-row aligned active length so stride bugs fail parity.
    backing_rows = 64
    active_rows = 37
    codes_backing = _random_codes((backing_rows, 8, width), "cuda")
    scale_backing = (
        torch.randint(
            120,
            127,
            (8 * words * backing_rows * 4,),
            dtype=torch.uint8,
            device="cuda",
        )
        .view(torch.int32)
        .contiguous()
    )
    scales_sliced = scale_backing.as_strided(
        (active_rows, 8, words), (1, words * backing_rows, backing_rows)
    )
    codes_sliced = codes_backing[:active_rows]
    assert grouped_fp8_output_projection_eligible(codes_sliced, scales_sliced)
    actual = attn._project_fp8(
        codes_sliced,
        scales_sliced,
        attn.fused_wo_a_weight,
        attn.fused_wo_a_scales,
        None,
    )
    assert fused_calls == 2
    inter_codes, inter_scales = grouped_fp8_projection_quantize_fp8(
        codes_sliced,
        scales_sliced,
        attn.fused_wo_a_weight,
        attn.fused_wo_a_scales,
        plan=attn._wo_a_grouped_fp8_plan,
    )
    expected = fp8_projection(
        inter_codes,
        inter_scales,
        attn.wo_b.weight,
        attn.wo_b_scales,
        None,
        plan=attn._wo_b_fp8_plan,
    )
    diff_norm = (actual.float() - expected.float()).norm()
    assert diff_norm <= 0.003 * expected.float().norm() + 1e-5

    # Above GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS, _project_fp8 falls back
    # to the separate two-kernel path cleanly.
    over_rows = GROUPED_FP8_OUTPUT_PROJECTION_MAX_TOKENS + 4
    over_codes = _random_codes((over_rows, 8, width), "cuda")
    over_storage = (
        torch.randint(
            120,
            127,
            (8 * words * over_rows * 4,),
            dtype=torch.uint8,
            device="cuda",
        )
        .view(torch.int32)
        .contiguous()
    )
    over_scales = over_storage.as_strided(
        (over_rows, 8, words), (1, words * over_rows, over_rows)
    )
    assert not grouped_fp8_output_projection_eligible(over_codes, over_scales)
    over_out = attn._project_fp8(
        over_codes,
        over_scales,
        attn.fused_wo_a_weight,
        attn.fused_wo_a_scales,
        None,
    )
    assert over_out.shape == (over_rows, 5120)
    assert fused_calls == 2

    # Bitwise numerics envelope must not plan the fused output projection.
    bitwise_attn = build_full_geometry_attention(seed=19, prepare_fused=False)
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
    bitwise_attn.prepare_fused_decode()
    assert bitwise_attn._fused_output_plan is None


@requires_blackwell
@torch.inference_mode()
def test_fused_joint_q_matches_separate_and_refreshes_in_place(
    pdl_for_fp8_gemm, monkeypatch
):
    """Verify fused joint Q matches separate projections across refresh."""
    _require_fused_cuda()
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")

    attn = _index_source_attention(seed=4510, aux_stream=torch.cuda.Stream())
    _load_decode_projections(attn, seed=4511)
    _load_indexer_q_projection(attn, seed=4512, scale_exp=123)
    attn.prepare_fused_decode()
    assert attn.fused_joint_q_weight is not None
    assert attn.fused_joint_q_scales is not None
    assert attn.fused_q_weight.data_ptr() == attn.fused_joint_q_weight.data_ptr()
    assert {"fused_joint_q_weight", "fused_joint_q_scales"}.isdisjoint(
        attn.state_dict()
    )

    separate = _index_source_attention(seed=4510, aux_stream=None)
    _load_decode_projections(separate, seed=4511)
    _load_indexer_q_projection(separate, seed=4512, scale_exp=123)
    with monkeypatch.context() as patched:
        patched.setitem(global_server_args_dict, "numerics", "rl-bitwise")
        separate.prepare_fused_decode()
    assert separate.fused_joint_q_weight is None
    assert separate.fused_q_weight is not None

    hidden = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16)
    backend, tables = _real_backend(max_bs=2, index_topk=4)
    _seed_ratio2_cache(backend, tables, seed=4515)
    initial_arena = backend.cache_pool.arena.buffer.clone()
    ref_backend, ref_tables = _real_backend(max_bs=2, index_topk=4)
    ref_backend.cache_pool.arena.buffer.copy_(initial_arena)
    req_indices = torch.arange(2, device="cuda", dtype=torch.int64)
    seq_lens = torch.tensor([70, 74], device="cuda", dtype=torch.int64)
    for b, t in ((backend, tables), (ref_backend, ref_tables)):
        b.refresh_decode_metadata(
            2,
            2,
            req_indices,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=t,
            for_graph_replay=False,
        )
    positions = backend.query_metadata(ForwardMode.DECODE).positions
    assert backend.indexer_needs_scores(2, positions, req_indices, ForwardMode.DECODE)
    backend.begin_indexer_forward()
    joint_out = attn(
        positions, hidden, _ctx(backend, 2, ForwardMode.DECODE), reduce_output=True
    )
    backend.end_indexer_forward()
    ref_backend.begin_indexer_forward()
    ref_out = separate(
        positions, hidden, _ctx(ref_backend, 2, ForwardMode.DECODE), reduce_output=True
    )
    ref_backend.end_indexer_forward()
    delta = (joint_out.float() - ref_out.float()).norm(dim=-1)
    assert torch.all(delta / ref_out.float().norm(dim=-1) < 0.055)

    # Capture a CUDA graph, reload both main Q and indexer Q, and verify replay.
    addresses = (
        attn.fused_joint_q_weight.data_ptr(),
        attn.fused_joint_q_scales.data_ptr(),
        attn.fused_q_weight.data_ptr(),
    )
    graph_backend, graph_tables = _real_backend(max_bs=2, index_topk=4)
    graph_backend.cache_pool.arena.buffer.copy_(initial_arena)
    graph_backend.init_forward_metadata_capture_cuda_graph(
        2,
        req_indices,
        seq_lens.to(torch.int32),
        ForwardMode.DECODE,
        block_tables=graph_tables,
    )
    graph_pos = graph_backend.query_metadata(ForwardMode.DECODE).positions
    ctx = _ctx(graph_backend, 2, ForwardMode.DECODE)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph_backend.begin_indexer_forward()
        attn(graph_pos, hidden, ctx, reduce_output=True)
        graph_backend.end_indexer_forward()
        graph_backend.cache_pool.arena.buffer.copy_(initial_arena)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            graph_backend.begin_indexer_forward()
            captured = attn(graph_pos, hidden, ctx, reduce_output=True)
            graph_backend.end_indexer_forward()
    torch.cuda.current_stream().wait_stream(stream)

    def replay_live() -> torch.Tensor:
        """Returns replayed output after restoring cache and live metadata."""
        graph_backend.cache_pool.arena.buffer.copy_(initial_arena)
        graph_backend.refresh_decode_metadata(
            2,
            2,
            req_indices,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=graph_tables,
            for_graph_replay=True,
        )
        graph.replay()
        return captured.clone()

    before = replay_live()
    _assert_bitwise(before, joint_out)

    _load_q_projection(attn, seed=4520, scale_exponent=124)
    _load_indexer_q_projection(attn, seed=4521, scale_exp=122)
    attn.prepare_fused_decode()
    assert (
        attn.fused_joint_q_weight.data_ptr(),
        attn.fused_joint_q_scales.data_ptr(),
        attn.fused_q_weight.data_ptr(),
    ) == addresses

    fresh = _index_source_attention(seed=4510, aux_stream=None)
    _load_decode_projections(fresh, seed=4511)
    _load_q_projection(fresh, seed=4520, scale_exponent=124)
    _load_indexer_q_projection(fresh, seed=4521, scale_exp=122)
    fresh.prepare_fused_decode()
    _assert_bitwise(attn.fused_joint_q_weight, fresh.fused_joint_q_weight)
    _assert_bitwise(attn.fused_joint_q_scales, fresh.fused_joint_q_scales)

    after = replay_live()
    eager_backend, eager_tables = _real_backend(max_bs=2, index_topk=4)
    eager_backend.cache_pool.arena.buffer.copy_(initial_arena)
    eager_backend.refresh_decode_metadata(
        2,
        2,
        req_indices,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=eager_tables,
        for_graph_replay=False,
    )
    eager_backend.begin_indexer_forward()
    eager_out = fresh(
        eager_backend.query_metadata(ForwardMode.DECODE).positions,
        hidden,
        _ctx(eager_backend, 2, ForwardMode.DECODE),
        reduce_output=True,
    )
    eager_backend.end_indexer_forward()
    _assert_bitwise(after, eager_out)
    assert not torch.allclose(before, after, rtol=0.01, atol=0.002)
    graph.reset()


@requires_blackwell
@torch.inference_mode()
def test_joint_compressor_matches_separate_and_respects_bitwise(monkeypatch):
    """Verify Blackwell joint compressor matches separate projections."""
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    bitwise_attn = _index_source_attention(seed=4600)
    with monkeypatch.context() as patched:
        patched.setitem(global_server_args_dict, "numerics", "rl-bitwise")
        bitwise_attn.prepare_joint_compressor()
    assert bitwise_attn.joint_compressor_weight is None

    attn = _index_source_attention(seed=4600)
    wkv_before = attn.compressor.wkv_wgate.weight.clone()
    wp_before = attn.indexer.weights_proj.weight.clone()
    attn.prepare_joint_compressor()
    assert attn.joint_compressor_weight is not None
    assert "joint_compressor_weight" not in attn.state_dict()
    assert (
        attn.compressor.wkv_wgate.weight.data_ptr()
        == attn.joint_compressor_weight.data_ptr()
    )
    assert (
        attn.indexer.weights_proj.weight.data_ptr()
        == attn.joint_compressor_weight[wkv_before.shape[0] :].data_ptr()
    )

    hidden = torch.randn(17, 512, device="cuda", dtype=torch.bfloat16)
    got_comp, got_weights = attn._project_joint_compressor(hidden)
    want_comp = dsv4_linear_fp32(hidden, wkv_before, override=None, solution=None)
    want_weights = F.linear(hidden, wp_before)
    torch.testing.assert_close(got_comp, want_comp, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_weights, want_weights, atol=2e-2, rtol=2e-2)

    # Refreshing after replacing parameters preserves the joint address.
    joint_ptr = attn.joint_compressor_weight.data_ptr()
    new_wkv = torch.randn_like(wkv_before) * 0.05
    new_wp = torch.randn_like(wp_before) * 0.05
    attn.compressor.wkv_wgate.weight.data = new_wkv
    attn.indexer.weights_proj.weight.data = new_wp
    attn.prepare_joint_compressor()
    assert attn.joint_compressor_weight.data_ptr() == joint_ptr
    got_comp2, got_weights2 = attn._project_joint_compressor(hidden)
    torch.testing.assert_close(
        got_comp2,
        dsv4_linear_fp32(hidden, new_wkv, override=None, solution=None),
        atol=1e-2,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        got_weights2, F.linear(hidden, new_wp), atol=2e-2, rtol=2e-2
    )


@requires_blackwell
@torch.inference_mode()
def test_query_warmup_bounds_fused_joint_q_to_decode_rows(
    pdl_for_fp8_gemm, monkeypatch
):
    """Verify startup warmup caps fused_joint_q at decode rows, not prefill."""
    _require_fused_cuda()
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "chunked_prefill_size", 256)
    monkeypatch.setitem(global_server_args_dict, "max_num_seqs", 16)
    monkeypatch.setitem(global_server_args_dict, "max_cudagraph_capture_size", 16)
    monkeypatch.setitem(global_server_args_dict, "speculative_algorithm", "MTP")
    monkeypatch.setitem(global_server_args_dict, "speculative_num_draft_tokens", 3)

    attn = _index_source_attention(seed=4530, aux_stream=None)
    _load_decode_projections(attn, seed=4531)
    _load_indexer_q_projection(attn, seed=4532, scale_exp=123)

    class _AttentionWarmupModel(BaseCausalLM):
        """Real V4.1 attention layer behind V4.1 post_quant_warmup."""

        def __init__(self, layer: DeepseekV41Attention):
            super().__init__(
                config=_supported_config(q_rank=1280),
                mapping=layer.mapping,
                encoder_only=True,
            )
            self.attn = layer
            self.monokernel = None

        def post_load_weights(self) -> None:
            v41.DeepseekV41ForCausalLM.post_load_weights(self)

        def post_quant_warmup(self) -> None:
            v41.DeepseekV41ForCausalLM.post_quant_warmup(self)

    recorded: list[tuple[tuple[int, ...], int]] = []
    real_warmup = v41.warmup_fp8_projection

    def observe_warmup(weight, weight_scales, max_tokens):
        recorded.append((tuple(weight.shape), max_tokens))
        return real_warmup(weight, weight_scales, max_tokens)

    monkeypatch.setattr(v41, "warmup_fp8_projection", observe_warmup)
    _AttentionWarmupModel(attn).post_quant_warmup()

    assert attn.fused_joint_q_weight is not None
    by_shape = dict(recorded)
    assert by_shape[tuple(attn.fused_q_weight.shape)] == 256
    assert by_shape[tuple(attn.wq_b.weight.shape)] == 256
    assert by_shape[tuple(attn.indexer.wq_b.weight.shape)] == 256
    assert by_shape[tuple(attn.fused_joint_q_weight.shape)] == 48
    assert (
        sum(shape == tuple(attn.fused_joint_q_weight.shape) for shape, _ in recorded)
        == 1
    )

    recorded.clear()
    v41._warmup_query_projections([attn, attn], 128, 32)
    assert dict(recorded)[tuple(attn.fused_joint_q_weight.shape)] == 32
    assert (
        sum(shape == tuple(attn.fused_joint_q_weight.shape) for shape, _ in recorded)
        == 1
    )

    recorded.clear()
    v41._warmup_query_projections([attn], 128, 0)
    assert tuple(attn.fused_joint_q_weight.shape) not in dict(recorded)
    assert dict(recorded)[tuple(attn.fused_q_weight.shape)] == 128


@requires_blackwell
@pytest.mark.usefixtures("pdl_for_fp8_gemm")
@torch.inference_mode()
def test_prefill_stage_uses_joint_compressor_for_ratio2_source(monkeypatch):
    """Verify staged prefill fuses ratio-2 compressor and index weight GEMM.

    Compares _forward_with_prefill_stage output and dequantized global/index
    KV with joint_compressor_weight prepared against the unfused baseline, on
    both a scored full-capacity batch and a short prefill that skips indexing.
    """
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    attn, hidden_size = _staged_kv_owner(2, aux_stream=torch.cuda.Stream())
    ref_backend, tables = _real_backend()
    joint_backend, _ = _real_backend()
    capacity = 128
    hidden = torch.randn(capacity, hidden_size, dtype=torch.bfloat16, device="cuda")

    def run_staged(backend, rows):
        meta = _extend(backend, tables, [rows], [0], [0], [rows])
        ctx = _ctx(backend, rows, ForwardMode.EXTEND)
        ctx.is_prefill_graph_dummy = rows == capacity
        backend.prepare_prefill_stage(ctx, rows, decoder=False)
        with active_forward(ctx), backend.prefill_graph_scope():
            return attn(meta.positions, hidden[:rows], ctx, reduce_output=True)

    # Baseline without joint_compressor_weight.
    assert attn.joint_compressor_weight is None
    expected_out = run_staged(ref_backend, capacity)
    expected_short = run_staged(ref_backend, 3)

    # Prepare joint_compressor_weight and rerun staged prefill.
    attn.prepare_joint_compressor()
    assert attn.joint_compressor_weight is not None
    actual_out = run_staged(joint_backend, capacity)
    torch.testing.assert_close(actual_out, expected_out, rtol=0.02, atol=0.002)
    # Dequantized global KV and index K written from the joint projection match.
    page = int(tables[R2][0, 0].item())
    slots = torch.arange(page * 64, (page + 1) * 64, device="cuda", dtype=torch.int64)
    got_global = dsv41.cache_gather(
        joint_backend.cache_pool.global_kv(2), slots, joint_backend.global_format, None
    )
    want_global = dsv41.cache_gather(
        ref_backend.cache_pool.global_kv(2), slots, ref_backend.global_format, None
    )
    torch.testing.assert_close(got_global, want_global, rtol=0.05, atol=0.05)
    got_index = dsv41.cache_gather(
        joint_backend.cache_pool.index_k(2), slots, joint_backend.index_format, None
    )
    want_index = dsv41.cache_gather(
        ref_backend.cache_pool.index_k(2), slots, ref_backend.index_format, None
    )
    torch.testing.assert_close(got_index, want_index, rtol=0.05, atol=0.05)

    # Short prefill that skips index scoring still matches the unfused baseline.
    actual_short = run_staged(joint_backend, 3)
    torch.testing.assert_close(actual_short, expected_short, rtol=0.02, atol=0.002)
