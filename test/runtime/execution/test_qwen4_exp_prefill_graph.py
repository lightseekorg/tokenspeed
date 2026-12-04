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

"""Qwen4-Exp's request-shaped state remains live in a padded prefill graph."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

import tokenspeed.runtime.layers.attention.qsa.indexer as qsa_indexer_module
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    active_forward,
    break_point,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp_ple import (
    PLEForwardMetadata,
)
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    qwen4_exp_ple_context_field,
    qwen4_exp_ple_conv_field,
)
from tokenspeed.runtime.layers.attention.qsa.indexer import QSAIndexer
from tokenspeed.runtime.layers.attention.qsa.metadata import QSASelection
from tokenspeed.runtime.layers.qwen4_exp_ple import Qwen4ExpPLELayer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ple_break_replays_ragged_rows_and_live_state_pages() -> None:
    class Lookup:
        def make_layout(self, global_num_tokens, count):
            return None

        def start(self, ids, layout):
            return ids

        def finish(self, pending):
            return pending.to(torch.float32).unsqueeze(-1)

    class Embedding(torch.nn.Module):
        eos_token_id = 0
        ngram_heads = 1

        def __init__(self):
            super().__init__()
            self.lookup = Lookup()

        def _ngram_ids_flat_cuda(
            self,
            flat_ids,
            initial,
            req,
            col,
            lengths_t,
            starts,
            need_tail,
            uniform_length,
            *,
            tail_out,
            tail_block_rows,
        ):
            if uniform_length:
                positions = torch.arange(flat_ids.numel(), device=flat_ids.device)
                req.copy_(positions // uniform_length)
                col.copy_(positions % uniform_length)
                lengths_t.fill_(uniform_length)
                starts.copy_(
                    torch.arange(initial.shape[0], device=flat_ids.device)
                    * uniform_length
                )
            return flat_ids, None

    class Projection(torch.nn.Module):
        def forward(self, values):
            return values.repeat(1, 4), None

    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    torch.nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.context_field_id = qwen4_exp_ple_context_field(0)
    layer.hidden_size = 2
    layer.hc_count = 1
    layer.hc_hidden_size = 2
    layer.ngram_size = 2
    layer.context_len = 1
    layer.ple_embedding = Embedding()
    layer.kv_proj = Projection()
    layer._prefetched = None
    layer._ple_backend = lambda ctx: ctx.attn_backend
    layer._metadata = lambda backend: backend.forward_metadata
    layer._gate_and_norm_cuda = lambda key, hidden, value: (value, value)

    def conv_sequences(values, initial, lengths, index, *, add_terms, **kwargs):
        return add_terms[0] + add_terms[1], initial, None

    layer._conv_sequences = conv_sequences
    context = torch.zeros((6, 1), dtype=torch.int64, device="cuda")
    conv = torch.zeros((6, 2, 1), dtype=torch.bfloat16, device="cuda")
    fields = {layer.context_field_id: context, qwen4_exp_ple_conv_field(0): conv}
    pool = SimpleNamespace(arena=SimpleNamespace(field=fields.__getitem__))

    def make_ctx(lengths, input_pages, output_pages):
        metadata = PLEForwardMetadata(
            input_blocks=torch.tensor(input_pages, dtype=torch.int32, device="cuda"),
            output_blocks=torch.tensor(output_pages, dtype=torch.int32, device="cuda"),
            query_lengths=lengths,
            verify_width=None,
        )
        return SimpleNamespace(
            bs=len(lengths),
            global_num_tokens=sum(lengths),
            forward_mode=ForwardMode.EXTEND,
            token_to_kv_pool=pool,
            # An ordinary capture: the layer reads the forward's own layout.
            attn_backend=SimpleNamespace(
                forward_metadata=metadata,
                prefill_metadata_is_capture_ready=False,
                prefill_index=lambda: None,
            ),
        )

    bucket = 8
    static_ids = torch.ones(bucket, dtype=torch.int64, device="cuda")
    static_hidden = torch.zeros((bucket, 2), dtype=torch.float32, device="cuda")
    dummy = make_ctx([bucket], [0], [1])

    def forward(ctx):
        hidden = static_hidden * 2
        return layer(hidden, static_ids, ctx) * 3

    for _ in range(2):
        forward(dummy)
    torch.cuda.synchronize()
    capture = BreakableCapture()
    with active_forward(dummy), capture:
        captured = forward(dummy)
    assert capture.num_segments == 3

    for lengths, input_pages, output_pages in (
        ([3, 2], [0, 0], [2, 3]),
        ([1], [3], [4]),
        ([2, 4], [2, 4], [1, 5]),
    ):
        live = make_ctx(lengths, input_pages, output_pages)
        count = sum(lengths)
        static_ids[:count].copy_(torch.arange(11, 11 + count, device="cuda"))
        static_hidden[:count].copy_(
            torch.arange(count * 2, device="cuda").reshape(count, 2)
        )
        context.zero_()
        conv.zero_()
        expected = forward(live).clone()
        expected_context = context.clone()
        expected_conv = conv.clone()
        context.zero_()
        conv.zero_()
        with active_forward(live):
            capture.replay(valid_rows=count)
        torch.testing.assert_close(captured[:count], expected[:count], rtol=0, atol=0)
        torch.testing.assert_close(context, expected_context, rtol=0, atol=0)
        torch.testing.assert_close(conv, expected_conv, rtol=0, atol=0)
        assert torch.count_nonzero(captured[count:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qsa_break_replays_live_rows_positions_and_cache_writes(monkeypatch) -> None:
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.layer_id = 0
    indexer.share_topk_for_mtp_iteration = False
    indexer.compressed_token_page_size = 256
    indexer.recent_page_size = 64
    indexer.compress_ratio = 4
    indexer._project_qk_raw = lambda hidden: (hidden[:, :1], hidden[:, :1])
    indexer.cache_fields = lambda pool: (None, pool.compressed, None)

    def write_and_compress(
        token_k, positions, logical, requests, qsa_locs, recent_locs, pool, **kwargs
    ):
        pool.cache[pool.write_page, : token_k.shape[0]] = token_k[:, 0] + positions
        return token_k

    indexer._write_and_compress = write_and_compress
    indexer._select = lambda q, logical, *args, **kwargs: QSASelection(
        torch.stack((logical.to(torch.int32), q[:, 0].to(torch.int32)), dim=-1),
        (logical // indexer.compress_ratio).unsqueeze(-1),
        indexer.compress_ratio,
    )
    pool = SimpleNamespace(
        cache=torch.zeros((6, 8), device="cuda"),
        compressed=torch.zeros((1, 1), device="cuda"),
        layerwise_load_tracker=None,
        write_page=1,
    )
    backend = Qwen4ExpBackend.__new__(Qwen4ExpBackend)
    # An ordinary capture: the rows are the forward's own, so the indexer breaks.
    backend.indexer_backend = SimpleNamespace(
        spec_num_tokens=1,
        is_draft=False,
        rows_are_capture_ready=lambda mode: False,
        scores_budget_bytes=lambda: 256 << 20,
    )
    backend.attention_backend = SimpleNamespace(sparse_topk=SparseTopKShare())

    def make_ctx(lengths, write_page):
        count = sum(lengths)
        logical = torch.arange(count, device="cuda", dtype=torch.int32) + write_page
        pool.write_page = write_page
        return SimpleNamespace(
            bs=len(lengths),
            num_extends=len(lengths),
            forward_mode=ForwardMode.EXTEND,
            draft_narrowing=None,
            attn_backend=backend,
            token_to_kv_pool=pool,
            layout=SimpleNamespace(
                logical_positions=logical,
                request_indices=torch.repeat_interleave(
                    torch.arange(len(lengths), device="cuda", dtype=torch.int32),
                    torch.tensor(lengths, device="cuda"),
                ),
                qsa_locs=logical,
                recent_locs=logical,
                complete_blocks=torch.ones(count, device="cuda", dtype=torch.int32),
                queries_per_request=(lengths[0] if len(set(lengths)) == 1 else None),
                qsa_page_table=pool.compressed,
                full_page_table=pool.compressed,
                full_kernel_page_size=64,
            ),
        )

    monkeypatch.setattr(
        qsa_indexer_module,
        "qsa_forward_layout",
        lambda ctx, total_tokens, **kwargs: ctx.layout,
    )
    bucket = 8
    static_hidden = torch.zeros((bucket, 2), device="cuda")
    static_positions = torch.zeros(bucket, dtype=torch.int64, device="cuda")
    dummy = make_ctx([bucket], 1)

    def forward(ctx, rows=bucket):
        return (
            indexer(static_hidden[:rows] * 2, static_positions[:rows], ctx).float() * 3
        )

    for _ in range(2):
        forward(dummy)
    torch.cuda.synchronize()
    capture = BreakableCapture()
    with active_forward(dummy), capture:
        captured = forward(dummy)
    assert capture.num_segments == 3

    for lengths, page in (([3, 2], 2), ([1], 3), ([2, 4], 4)):
        live = make_ctx(lengths, page)
        count = sum(lengths)
        static_hidden[:count].copy_(
            torch.arange(count * 2, device="cuda").reshape(count, 2)
        )
        static_positions[:count].copy_(torch.arange(10, 10 + count, device="cuda"))
        pool.cache.zero_()
        expected = forward(live, count).clone()
        expected_cache = pool.cache.clone()
        pool.cache.zero_()
        pool.write_page = page
        with active_forward(live):
            capture.replay(valid_rows=count)
        torch.testing.assert_close(captured[:count], expected, rtol=0, atol=0)
        torch.testing.assert_close(pool.cache, expected_cache, rtol=0, atol=0)
        assert torch.count_nonzero(captured[count:]) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gdn_layers_replay_inline_with_padded_request_slots() -> None:
    """Qwen4-Exp's GDN layers at the model's TP1 geometry (16 key, 32 value
    heads) run inside the prefill graph where the selected scan is capturable.

    One capture at four request slots replays one to four live requests --
    one of them long enough for the scan to split it into time groups -- and
    leaves the outputs and every state block as the eager forward on the
    scheduler's own metadata does. Only the full-attention layer remains a
    graph break.
    """
    from tokenspeed_kernel.ops.attention.gdn import gdn_chunk_prefill_capturable

    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
        HybridLinearAttnBackend,
    )
    from tokenspeed.runtime.layers.attention.backends.state.gdn import (
        GdnAttnBackend,
    )
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.linear_attn import (
        LinearAttnConfig,
    )
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    key_heads, value_heads, head_dim, slots, bucket = 16, 32, 128, 4, 2048
    if not gdn_chunk_prefill_capturable(
        torch.bfloat16,
        head_dim=head_dim,
        value_head_dim=head_dim,
        num_q_heads=key_heads,
        num_v_heads=value_heads,
        qk_l2norm=True,
        state_checkpoints=False,
    ):
        pytest.skip("the selected GDN scan is not graph-capturable here")

    class FullAttention(AttentionBackend):
        """Stands in for the paged full-attention router, which needs a KV arena."""

        def init_forward_metadata(self, *args, **kwargs) -> None:
            pass

        def forward_extend(self, q, k, v, layer, token_to_kv_pool, bs, **kwargs):
            return q * 2 + 1

    spec = MHAConfig(
        num_attention_heads=16, num_kv_heads=2, head_dim=256, attn_tp_size=1
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=4096,
        max_bs=slots,
        max_resident_requests=slots,
        is_draft=False,
        speculative_num_draft_tokens=1,
        components=(
            spec,
            LinearAttnConfig(
                num_k_heads=key_heads,
                num_v_heads=value_heads,
                head_k_dim=head_dim,
                head_v_dim=head_dim,
                conv_kernel_size=4,
                layer_ids=(0, 2),
                tp_size=1,
            ),
        ),
    )
    gdn = GdnAttnBackend(
        config,
        spec,
        writes_state_checkpoints_in_forward=False,
        defer_recurrent_state=False,
    )
    root = Qwen4ExpBackend(
        config,
        HybridLinearAttnBackend(FullAttention(config, spec), gdn, [1]),
        None,
        None,
    )
    assert root.admits_prefill_graph(bucket, slots, ForwardMode.EXTEND)

    torch.manual_seed(3)
    key_dim, value_dim = key_heads * head_dim, value_heads * head_dim
    channels = 2 * key_dim + value_dim
    slabs = {
        layer: (
            torch.randn(16, channels, 3, device="cuda", dtype=torch.bfloat16),
            torch.randn(16, value_heads, head_dim, head_dim, device="cuda") * 0.1,
        )
        for layer in (0, 2)
    }
    initial = {layer: tuple(t.clone() for t in slab) for layer, slab in slabs.items()}

    class StatePool:
        """The GDN layers' conv and recurrent slabs behind a one-group contract."""

        arena = SimpleNamespace(
            runtime_contract=SimpleNamespace(
                prefix_granularity=128,
                group_specs=(SimpleNamespace(group_id="state", attn_kind="state"),),
            )
        )
        state_group_by_layer = {layer: "state" for layer in slabs}

        def get_component(self, layer_id, name):
            conv, recurrent = slabs[layer_id]
            return conv if name == "conv_state" else recurrent

    root.set_cache_pool(StatePool())
    root.init_prefill_graph_state(bucket, slots)
    inputs = {
        layer: dict(
            mixed_qkv=torch.randn(
                bucket, channels, device="cuda", dtype=torch.bfloat16
            ),
            conv_weights=torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16)
            * 0.1,
            bias=None,
            activation="silu",
            key_dim=key_dim,
            value_dim=value_dim,
            attention_tp_size=1,
            head_k_dim=head_dim,
            head_v_dim=head_dim,
            a=torch.randn(bucket, value_heads, device="cuda", dtype=torch.bfloat16),
            b=torch.randn(bucket, value_heads, device="cuda", dtype=torch.bfloat16),
            A_log=torch.log(torch.arange(1, value_heads + 1, device="cuda").float()),
            dt_bias=torch.rand(value_heads, device="cuda") - 4,
            layer_id=layer,
            seq_len=bucket,
        )
        for layer in (0, 2)
    }

    def metadata(rows):
        """Scheduler metadata of ``(new tokens, cached prefix, live block)`` rows."""
        lengths = torch.tensor([row[0] for row in rows], dtype=torch.int32)
        prefixes = torch.tensor([row[1] for row in rows], dtype=torch.int32)
        table = [[1 if row[1] else 0, row[2]] for row in rows]
        root.init_forward_metadata(
            bs=len(rows),
            num_extends=len(rows),
            req_pool_indices=torch.arange(len(rows), dtype=torch.int32, device="cuda"),
            seq_lens=(prefixes + lengths).cuda(),
            forward_mode=ForwardMode.EXTEND,
            block_tables={
                "state": torch.tensor(table, dtype=torch.int32, device="cuda")
            },
            extend_seq_lens=lengths.cuda(),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=prefixes.cuda(),
            extend_prefix_lens_cpu=prefixes,
            extend_replay_lens_cpu=torch.zeros_like(prefixes),
            extend_prompt_lens_cpu=prefixes + lengths,
            extend_with_prefix=bool(prefixes.any()),
            query_shard=None,
            extend_state_checkpoint_lens_cpu=torch.zeros_like(prefixes),
        )
        return gdn.forward_metadata

    def gdn_layer(layer, bs):
        kwargs = dict(inputs[layer], mixed_qkv=inputs[layer]["mixed_qkv"] * 1)
        return root.forward(
            None, None, None, None, None, ForwardMode.EXTEND, bs, **kwargs
        )

    # The full-attention layer's break belongs to the model-facing
    # PagedAttention.attend; the hybrid backend breaks only GDN layers.
    @break_point
    def full_attention(q, bs):
        return root.forward(
            q, None, None, SimpleNamespace(layer_id=1), None, ForwardMode.EXTEND, bs
        )

    def forward(bs):
        first = gdn_layer(0, bs)
        attended = full_attention(first.flatten(1) * 1, bs)
        return attended + gdn_layer(2, bs).flatten(1)

    def reset():
        for layer, (conv, states) in slabs.items():
            conv.copy_(initial[layer][0])
            states.copy_(initial[layer][1])

    # Balanced fresh requests on spare blocks, like make_dummy_batch.
    metadata([(bucket // slots, 0, 8 + row) for row in range(slots)])
    assert root.prepare_prefill_metadata(
        bucket, slots, ForwardMode.EXTEND, capture=True
    )
    ctx = SimpleNamespace(forward_mode=ForwardMode.EXTEND, bs=slots, num_extends=slots)
    forward(slots)
    torch.cuda.synchronize()
    graph = BreakableCapture()
    with active_forward(ctx), graph:
        output = forward(slots)
    assert graph.num_segments == 3  # Only full attention remains a break.

    cases = [
        [(1700, 50303, 2)],
        [(100, 0, 2), (1500, 0, 3)],
        [(1, 0, 2), (77, 900, 3), (300, 0, 4)],
        [(500, 0, 2), (500, 0, 3), (500, 0, 4), (500, 0, 5)],
    ]
    for rows in cases:
        tokens = sum(row[0] for row in rows)
        source = metadata(rows)
        reset()
        plain = forward(len(rows))[:tokens].clone()
        plain_slabs = {layer: tuple(t.clone() for t in s) for layer, s in slabs.items()}
        gdn.forward_metadata = replace(source)
        assert root.prepare_prefill_metadata(
            bucket, slots, ForwardMode.EXTEND, capture=False
        )
        assert gdn.prefill_metadata_is_capture_ready
        reset()
        live = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, bs=len(rows), num_extends=len(rows)
        )
        with active_forward(live):
            graph.replay(valid_rows=tokens)
        assert torch.equal(output[:tokens], plain)
        for layer, (conv, states) in slabs.items():
            assert torch.equal(conv, plain_slabs[layer][0])
            assert torch.equal(states, plain_slabs[layer][1])
