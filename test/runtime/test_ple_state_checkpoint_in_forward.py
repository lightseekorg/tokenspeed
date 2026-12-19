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

"""A Qwen4-Exp PLE layer writes the in-forward State checkpoint on CUDA.

The PLE analogue of ``test_gdn_state_checkpoint_in_forward.py``: an extend
row whose chunk spans a checkpoint stores, into its third block, the PLE
state a prefix ending at the checkpoint leaves -- the trailing token context
and the short conv's input window. That block must equal, bit for bit, what a
forward over the same tokens ending exactly at the checkpoint writes into its
live block.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed.runtime.configs.qwen4_exp_config import (  # noqa: E402
    Qwen4ExpTextConfig,
)
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.layers.attention.backends.base import (  # noqa: E402
    AttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (  # noqa: E402
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp_ple import (  # noqa: E402
    Qwen4ExpPLEBackend,
)
from tokenspeed.runtime.layers.attention.backends.state.checkpoint import (  # noqa: E402
    in_forward_state_checkpoints,
)
from tokenspeed.runtime.layers.attention.configs.base import (  # noqa: E402
    AttnConfig,
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (  # noqa: E402
    QWEN4_EXP_PLE_CACHE_GROUP,
    qwen4_exp_ple_context_field,
    qwen4_exp_ple_conv_field,
)
from tokenspeed.runtime.layers.qwen4_exp_ple import Qwen4ExpPLELayer  # noqa: E402
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (  # noqa: E402
    TorchMemorySaverAdapter,
)

PAGES = 16
# Blocks of the PLE group's pool (0 is the null block).
SEED_BLOCK = 5  # row 1's history, written by a first forward
LIVE_BLOCK = 6  # row 1's live block in the spanning forward
CHECKPOINT_BLOCK = 7  # row 1's in-forward checkpoint block
REFERENCE_BLOCK = 8  # the live block of the forward ending at the checkpoint
HISTORY = 24  # row 1's tokens before the spanning forward
CHUNK = 40  # row 1's tokens in the spanning forward
OFFSET = 32  # the checkpoint, OFFSET tokens into row 1's chunk
OTHER = 20  # row 0: a fresh request in the same batch, without a checkpoint


def _config() -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[1],
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=257,
        make_ngram_vocab_size_divisible_by=8,
        ple_offload_embedding=False,
        hc_count=2,
        num_experts=None,
        eos_token_id=7,
    )


def _backend(fields: dict[str, torch.Tensor]) -> Qwen4ExpPLEBackend:
    """The real PLE backend over a stand-in arena holding ``fields``."""
    backend = Qwen4ExpPLEBackend(
        SimpleNamespace(
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            is_draft=False,
            speculative_num_draft_tokens=1,
        ),
        SimpleNamespace(
            num_attention_heads=1, num_kv_heads=1, attn_tp_size=1, head_dim=8
        ),
    )
    backend.set_cache_pool(
        SimpleNamespace(
            field_layer_range=range(2),
            _field_layer_id=lambda layer: layer,
            layerwise_load_tracker=None,
            arena=SimpleNamespace(
                plan=SimpleNamespace(
                    fields=tuple(
                        SimpleNamespace(
                            group_id=QWEN4_EXP_PLE_CACHE_GROUP, field_id=field_id
                        )
                        for field_id in fields
                    )
                ),
                field=fields.__getitem__,
                runtime_contract=SimpleNamespace(
                    group_specs=(
                        SimpleNamespace(
                            group_id=QWEN4_EXP_PLE_CACHE_GROUP, attn_kind="state"
                        ),
                    )
                ),
            ),
        )
    )
    backend.init_cuda_graph_state(4)
    return backend


def _composite(ple_backend: Qwen4ExpPLEBackend) -> Qwen4ExpBackend:
    """The model's composite backend around ``ple_backend``: the layer finds
    its PLE backend there, as in serving."""
    spec = SoftmaxAttnConfig(
        num_attention_heads=1, num_kv_heads=1, head_dim=8, attn_tp_size=1
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=PAGES,
        max_bs=4,
        max_resident_requests=4,
        components=(spec,),
    )
    return Qwen4ExpBackend(config, AttentionBackend(config, spec), ple_backend, None)


def _extend_ctx(composite: Qwen4ExpBackend, lengths: torch.Tensor) -> ForwardContext:
    """The context of an extend forward of ``lengths`` new tokens per request."""
    bs = lengths.numel()
    return ForwardContext(
        attn_backend=composite,
        token_to_kv_pool=composite.ple_backend.cache_pool,
        bs=bs,
        num_extends=bs,
        input_num_tokens=int(lengths.sum()),
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(
            num_extends=bs, num_prefill_outputs=bs, num_decodes=0, decode_width=1
        ),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_spanning_forward_stores_what_a_forward_ending_there_leaves():
    torch.manual_seed(0)
    config = _config()
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            layer = Qwen4ExpPLELayer(
                config,
                Mapping(rank=0, world_size=1),
                layer_id=0,
                ple_layer_index=0,
                quant_config=None,
                prefix="model.layers.0.ple",
            )
    finally:
        torch.set_default_dtype(previous_dtype)
    with torch.no_grad():
        for parameter in layer.parameters():
            if parameter.is_floating_point():
                parameter.copy_(torch.randn_like(parameter, dtype=torch.float32))
        layer.ple_embedding.refresh_ngram_reciprocals()
    hc_hidden, state_len = config.short_conv_state_shape
    assert state_len > 0 and config.ngram_context_len > 0

    context_field = qwen4_exp_ple_context_field(0)
    conv_field = qwen4_exp_ple_conv_field(0)
    fields = {
        context_field: torch.zeros(
            PAGES, config.ngram_context_len, dtype=torch.int64, device="cuda"
        ),
        conv_field: torch.zeros(
            PAGES, hc_hidden, state_len, dtype=torch.bfloat16, device="cuda"
        ),
    }
    backend = _backend(fields)
    layer._ple_backend = lambda ctx: backend

    history_ids = torch.randint(0, 128, (HISTORY,), device="cuda")
    history_hidden = torch.randn(HISTORY, hc_hidden, device="cuda").bfloat16()
    other_ids = torch.randint(0, 128, (OTHER,), device="cuda")
    other_hidden = torch.randn(OTHER, hc_hidden, device="cuda").bfloat16()
    chunk_ids = torch.randint(0, 128, (CHUNK,), device="cuda")
    chunk_hidden = torch.randn(CHUNK, hc_hidden, device="cuda").bfloat16()

    def forward(rows, input_ids, hidden_states, checkpoint_lens=None):
        """One extend forward over ``rows``.

        Each row is ``(tokens before, new tokens, block row)`` for one request.
        """
        before = torch.tensor([row[0] for row in rows], dtype=torch.int32)
        lengths = torch.tensor([row[1] for row in rows], dtype=torch.int32)
        bs = len(rows)
        backend.init_forward_metadata(
            bs,
            bs,
            torch.arange(bs, dtype=torch.int32, device="cuda"),
            (before + lengths).cuda(),
            ForwardMode.EXTEND,
            block_tables={
                QWEN4_EXP_PLE_CACHE_GROUP: torch.tensor(
                    [row[2] for row in rows], dtype=torch.int32, device="cuda"
                )
            },
            extend_seq_lens=lengths.cuda(),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=before.cuda(),
            extend_prefix_lens_cpu=before,
            extend_replay_lens_cpu=torch.zeros_like(before),
            extend_prompt_lens_cpu=before + lengths,
            extend_with_prefix=bool(before.any()),
            query_shard=None,
            extend_state_checkpoint_lens_cpu=checkpoint_lens,
        )
        ctx = SimpleNamespace(
            bs=bs,
            forward_mode=ForwardMode.EXTEND,
            token_to_kv_pool=backend.cache_pool,
            global_num_tokens=None,
        )
        return layer(hidden_states, input_ids, ctx)

    # Row 1's history: its first chunk leaves the seed block.
    forward([(0, HISTORY, [1, SEED_BLOCK])], history_ids, history_hidden)
    # The spanning forward: a fresh row 0 beside row 1, whose chunk starts at
    # packed row OTHER and writes the checkpoint OFFSET tokens in.
    forward(
        [
            (0, OTHER, [2, 3, -1]),
            (HISTORY, CHUNK, [SEED_BLOCK, LIVE_BLOCK, CHECKPOINT_BLOCK]),
        ],
        torch.cat((other_ids, chunk_ids)),
        torch.cat((other_hidden, chunk_hidden)),
        checkpoint_lens=torch.tensor([0, OFFSET], dtype=torch.int32),
    )
    assert backend.forward_metadata.state_checkpoints is not None
    # A forward over the same tokens ending at the checkpoint.
    forward(
        [(HISTORY, OFFSET, [SEED_BLOCK, REFERENCE_BLOCK])],
        chunk_ids[:OFFSET],
        chunk_hidden[:OFFSET],
    )
    assert backend.forward_metadata.state_checkpoints is None
    torch.cuda.synchronize()

    context = fields[context_field]
    conv = fields[conv_field]
    assert torch.equal(context[CHECKPOINT_BLOCK], context[REFERENCE_BLOCK])
    assert torch.equal(conv[CHECKPOINT_BLOCK], conv[REFERENCE_BLOCK])
    assert context[CHECKPOINT_BLOCK].tolist() == (
        chunk_ids[OFFSET - config.ngram_context_len : OFFSET].tolist()
    )
    assert conv[CHECKPOINT_BLOCK].abs().sum() > 0, "the window holds real inputs"
    assert not torch.equal(
        conv[LIVE_BLOCK], conv[CHECKPOINT_BLOCK]
    ), "the live block holds the chunk end"
    # Row 0 wrote only its live block.
    assert conv[3].abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ple_checkpoint_writer_reuses_uploaded_positions_without_host_sync():
    config = _config()
    with torch.device("cuda"):
        layer = Qwen4ExpPLELayer(
            config,
            Mapping(rank=0, world_size=1),
            layer_id=0,
            ple_layer_index=0,
            quant_config=None,
            prefix="model.layers.0.ple",
        )
    lengths = torch.tensor([20, 40], dtype=torch.int32)
    offsets = torch.tensor([0, 32], dtype=torch.int32)
    tables = {
        QWEN4_EXP_PLE_CACHE_GROUP: torch.tensor(
            [[0, 1, -1], [0, 2, 7]], dtype=torch.int32, device="cuda"
        )
    }
    checkpoints = in_forward_state_checkpoints(
        offsets, lengths, 2, tables, tuple(tables)
    )
    starts = torch.tensor([0, 20], dtype=torch.int64, device="cuda")
    flat_ids = torch.arange(60, dtype=torch.int64, device="cuda")
    initial_context = torch.zeros(
        2, config.ngram_context_len, dtype=torch.int64, device="cuda"
    )
    width, window = config.short_conv_state_shape
    conv_inputs = torch.zeros(60, width, dtype=torch.bfloat16, device="cuda")
    context_field = torch.zeros(
        PAGES, config.ngram_context_len, dtype=torch.int64, device="cuda"
    )
    conv_field = torch.zeros(PAGES, width, window, dtype=torch.bfloat16, device="cuda")
    write_args = (
        checkpoints,
        flat_ids,
        initial_context,
        conv_inputs,
        starts,
        context_field,
        conv_field,
    )
    layer._write_checkpoints(*write_args)
    torch.cuda.synchronize()
    previous_sync_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        layer._write_checkpoints(*write_args)
    finally:
        torch.cuda.set_sync_debug_mode(previous_sync_mode)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_inline_prefill_capture_matches_the_live_layout():
    """A prefill graph records the PLE layer over the backend's fixed index.

    One capture at a 64-row bucket and four request slots replays batches of
    one to three requests, a carried prefix included, and leaves the live
    rows' outputs and every written state page as the forward on its live
    layout does; the padding rows leave the layer zero.
    """
    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        active_forward,
    )

    torch.manual_seed(0)
    config = _config()
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            layer = Qwen4ExpPLELayer(
                config,
                Mapping(rank=0, world_size=1),
                layer_id=0,
                ple_layer_index=0,
                quant_config=None,
                prefix="model.layers.0.ple",
            )
    finally:
        torch.set_default_dtype(previous_dtype)
    with torch.no_grad():
        for parameter in layer.parameters():
            if parameter.is_floating_point():
                parameter.copy_(torch.randn_like(parameter, dtype=torch.float32))
        layer.ple_embedding.refresh_ngram_reciprocals()
    hc_hidden, state_len = config.short_conv_state_shape
    fields = {
        qwen4_exp_ple_context_field(0): torch.randint(
            1, 128, (PAGES, config.ngram_context_len), device="cuda"
        ),
        qwen4_exp_ple_conv_field(0): torch.randn(
            PAGES, hc_hidden, state_len, device="cuda"
        ).bfloat16(),
    }
    initial = {name: field.clone() for name, field in fields.items()}
    backend = _backend(fields)
    composite = _composite(backend)
    bucket, slots = 64, 4
    backend.init_prefill_graph_state(bucket, slots)

    def begin(rows):
        """Metadata of ``(tokens before, new tokens, block row)`` requests."""
        before = torch.tensor([row[0] for row in rows], dtype=torch.int32)
        lengths = torch.tensor([row[1] for row in rows], dtype=torch.int32)
        bs = len(rows)
        backend.init_forward_metadata(
            bs,
            bs,
            torch.arange(bs, dtype=torch.int32, device="cuda"),
            (before + lengths).cuda(),
            ForwardMode.EXTEND,
            block_tables={
                QWEN4_EXP_PLE_CACHE_GROUP: torch.tensor(
                    [row[2] for row in rows], dtype=torch.int32, device="cuda"
                )
            },
            extend_seq_lens=lengths.cuda(),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=before.cuda(),
            extend_prefix_lens_cpu=before,
            extend_replay_lens_cpu=torch.zeros_like(before),
            extend_prompt_lens_cpu=before + lengths,
            extend_with_prefix=bool(before.any()),
            query_shard=None,
        )
        return _extend_ctx(composite, lengths)

    def reset():
        for name, field in fields.items():
            field.copy_(initial[name])

    static_ids = torch.ones(bucket, dtype=torch.int64, device="cuda")
    static_hidden = torch.zeros(bucket, hc_hidden, device="cuda").bfloat16()

    def forward(ctx):
        # The prefetch is recorded inline too, as the model starts it.
        layer.start_prefetch(static_ids, ctx)
        return layer(static_hidden * 1, static_ids, ctx)

    dummy = begin([(0, bucket // slots, [0, 9 + slot]) for slot in range(slots)])
    assert backend.prepare_prefill_metadata(
        bucket, slots, ForwardMode.EXTEND, capture=True
    )
    forward(dummy)
    torch.cuda.synchronize()
    graph = BreakableCapture(
        memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda")
    )
    with active_forward(dummy), graph:
        captured = forward(dummy)
    assert graph.num_segments == 1  # the layer and its prefetch run inline

    cases = [
        [(0, 50, [0, 1])],
        [(24, 9, [5, 2]), (0, 30, [0, 3])],
        [(0, 1, [0, 1]), (40, 20, [6, 2]), (0, 7, [0, 4])],
    ]
    for rows in cases:
        live = sum(row[1] for row in rows)
        ids = torch.randint(1, 128, (live,), device="cuda")
        hidden = torch.randn(live, hc_hidden, device="cuda").bfloat16()
        ctx = begin(rows)
        reset()
        expected = layer(hidden, ids, ctx).clone()
        expected_fields = {name: field.clone() for name, field in fields.items()}
        ctx = begin(rows)
        assert backend.prepare_prefill_metadata(
            bucket, slots, ForwardMode.EXTEND, capture=False
        )
        static_ids.fill_(1)
        static_ids[:live].copy_(ids)
        static_hidden.zero_()
        static_hidden[:live].copy_(hidden)
        reset()
        with active_forward(ctx):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured[:live], expected)
        assert torch.count_nonzero(captured[live:]) == 0
        for name, field in fields.items():
            assert torch.equal(field, expected_fields[name]), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_inline_prefill_capture_stores_in_forward_checkpoints():
    """A replay of the inline PLE capture lays out a checkpoint forward too.

    The graph recorded the layer over the backend's fixed index, so a forward
    carrying an in-forward State checkpoint must refresh that index like any
    other: left as the previous forward wrote it, the replay would run that
    forward's layout and state blocks over this one's rows. After a forward
    of another layout, a batch whose resumed row writes a checkpoint leaves
    the live rows' outputs and every state page, the checkpoint block
    included, as the forward on its live layout does.
    """
    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        active_forward,
    )

    torch.manual_seed(0)
    config = _config()
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            layer = Qwen4ExpPLELayer(
                config,
                Mapping(rank=0, world_size=1),
                layer_id=0,
                ple_layer_index=0,
                quant_config=None,
                prefix="model.layers.0.ple",
            )
    finally:
        torch.set_default_dtype(previous_dtype)
    with torch.no_grad():
        for parameter in layer.parameters():
            if parameter.is_floating_point():
                parameter.copy_(torch.randn_like(parameter, dtype=torch.float32))
        layer.ple_embedding.refresh_ngram_reciprocals()
    hc_hidden, state_len = config.short_conv_state_shape
    context_field = qwen4_exp_ple_context_field(0)
    conv_field = qwen4_exp_ple_conv_field(0)
    fields = {
        context_field: torch.randint(
            1, 128, (PAGES, config.ngram_context_len), device="cuda"
        ),
        conv_field: torch.randn(PAGES, hc_hidden, state_len, device="cuda").bfloat16(),
    }
    initial = {name: field.clone() for name, field in fields.items()}
    backend = _backend(fields)
    composite = _composite(backend)
    bucket, slots = 64, 4
    backend.init_prefill_graph_state(bucket, slots)

    def begin(rows, checkpoint_lens=None):
        """Metadata of ``(tokens before, new tokens, block row)`` requests."""
        before = torch.tensor([row[0] for row in rows], dtype=torch.int32)
        lengths = torch.tensor([row[1] for row in rows], dtype=torch.int32)
        bs = len(rows)
        backend.init_forward_metadata(
            bs,
            bs,
            torch.arange(bs, dtype=torch.int32, device="cuda"),
            (before + lengths).cuda(),
            ForwardMode.EXTEND,
            block_tables={
                QWEN4_EXP_PLE_CACHE_GROUP: torch.tensor(
                    [row[2] for row in rows], dtype=torch.int32, device="cuda"
                )
            },
            extend_seq_lens=lengths.cuda(),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=before.cuda(),
            extend_prefix_lens_cpu=before,
            extend_replay_lens_cpu=torch.zeros_like(before),
            extend_prompt_lens_cpu=before + lengths,
            extend_with_prefix=bool(before.any()),
            query_shard=None,
            extend_state_checkpoint_lens_cpu=checkpoint_lens,
        )
        return _extend_ctx(composite, lengths)

    def reset():
        for name, field in fields.items():
            field.copy_(initial[name])

    static_ids = torch.ones(bucket, dtype=torch.int64, device="cuda")
    static_hidden = torch.zeros(bucket, hc_hidden, device="cuda").bfloat16()

    def forward(ctx):
        layer.start_prefetch(static_ids, ctx)
        return layer(static_hidden * 1, static_ids, ctx)

    # The capture's dummy batch carries no checkpoint, as at startup.
    dummy = begin([(0, bucket // slots, [0, 9 + slot]) for slot in range(slots)])
    assert backend.prepare_prefill_metadata(
        bucket, slots, ForwardMode.EXTEND, capture=True
    )
    forward(dummy)
    torch.cuda.synchronize()
    graph = BreakableCapture(
        memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda")
    )
    with active_forward(dummy), graph:
        captured = forward(dummy)
    assert graph.num_segments == 1  # the checkpoint writes record inline too

    def replay(rows, checkpoint_lens=None):
        """Replay ``rows`` and compare with the forward on its live layout."""
        live = sum(row[1] for row in rows)
        ids = torch.randint(1, 128, (live,), device="cuda")
        hidden = torch.randn(live, hc_hidden, device="cuda").bfloat16()
        ctx = begin(rows, checkpoint_lens)
        reset()
        expected = layer(hidden, ids, ctx).clone()
        expected_fields = {name: field.clone() for name, field in fields.items()}
        ctx = begin(rows, checkpoint_lens)
        assert backend.prepare_prefill_metadata(
            bucket, slots, ForwardMode.EXTEND, capture=False
        )
        # The forward's own layout, not the one the previous replay left.
        index = backend.prefill_index()
        assert index is not None
        assert index.lengths.tolist() == [row[1] for row in rows] + [0] * (
            slots - len(rows)
        )
        static_ids.fill_(1)
        static_ids[:live].copy_(ids)
        static_hidden.zero_()
        static_hidden[:live].copy_(hidden)
        reset()
        with active_forward(ctx):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured[:live], expected)
        assert torch.count_nonzero(captured[live:]) == 0
        for name, field in fields.items():
            assert torch.equal(field, expected_fields[name]), name

    # A forward of another layout first: the fixed index holds its rows.
    replay([(0, 50, [0, 1])])
    # A fresh row beside a resumed row whose chunk spans a checkpoint.
    replay(
        [
            (0, OTHER, [2, 3, -1]),
            (HISTORY, CHUNK, [SEED_BLOCK, LIVE_BLOCK, CHECKPOINT_BLOCK]),
        ],
        checkpoint_lens=torch.tensor([0, OFFSET], dtype=torch.int32),
    )
    assert backend.forward_metadata.state_checkpoints is not None
    for name, field in fields.items():
        assert not torch.equal(
            field[CHECKPOINT_BLOCK], initial[name][CHECKPOINT_BLOCK]
        ), f"{name}: the checkpoint block was written"
    assert fields[context_field][CHECKPOINT_BLOCK].tolist() == (
        static_ids[OTHER + OFFSET - config.ngram_context_len : OTHER + OFFSET].tolist()
    )
    # A forward without one again: the checkpoint slots are cleared.
    replay([(24, 9, [5, 2]), (0, 30, [0, 3])])
    assert backend.prefill_index().checkpoint_blocks.tolist() == [-1] * slots
