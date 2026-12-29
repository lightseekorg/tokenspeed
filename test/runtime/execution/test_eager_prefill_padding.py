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
"""Eager pure extends padded to the inner model's row tile (CPU).

Under ``--enable-eager-prefill-padding``, an inner model whose prefill fast
paths take only whole row tiles (``RowTiledPrefillModel``) has its eager pure
extends run padded to the next multiple of its tile, the way a bucket replay
pads: filler rows past the real ones, breaks that see the real rows only, and a
logits tail over the real rows.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution import prefill_graph  # noqa: E402
from tokenspeed.runtime.execution.breakable_cuda_graph import (  # noqa: E402
    break_point,
    current_forward_ctx,
    current_valid_rows,
    slice_to_real_tokens,
)
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.model_executor import ModelExecutor  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.execution.prefill_graph import (  # noqa: E402
    PrefillGraph,
    PrefillRowTiles,
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (  # noqa: E402
    TorchMemorySaverAdapter,
)

_TILE, _MAX_ROWS = 2048, 16384
_ROW_TILES = PrefillRowTiles(
    tile=_TILE, tile_from_rows=0, coarse_tile=_TILE, max_rows=_MAX_ROWS
)


class _TiledInner:
    """An inner model with one attention break, asking for ``row_tile``."""

    def __init__(self, row_tile=_ROW_TILES):
        self.row_tile = row_tile
        self.calls = []

    def embed_tokens(self, input_ids):
        return input_ids.float()[:, None].repeat(1, 2)

    def prefill_row_tile(self):
        return self.row_tile

    @break_point
    def attention(self, hidden):
        # Its kernel is indexed by the live metadata: real rows only.
        (real,) = slice_to_real_tokens(current_valid_rows(), hidden)
        return real * 2

    def __call__(self, input_ids, positions, ctx, *, input_embeds):
        self.calls.append(
            SimpleNamespace(
                input_ids=input_ids.clone(),
                positions=positions.clone(),
                input_embeds=input_embeds.clone(),
                ctx_rows=ctx.input_num_tokens,
                valid_rows=current_valid_rows(),
                ambient=current_forward_ctx(),
            )
        )
        hidden = self.attention(input_embeds) + 1
        return hidden, [hidden * 3]


def _graph(inner, *, is_generation=True, requires_history=False, **config_changes):
    """A graph owner over ``inner``, with no prefill graphs to capture."""
    config = SimpleNamespace(
        enforce_eager=False,
        disable_prefill_graph=False,
        enable_eager_prefill_padding=True,
        data_parallel_size=1,
        pp_size=1,
        world_size=8,
        model_is_mrope=False,
    )
    vars(config).update(config_changes)
    model_runner = SimpleNamespace(
        model=SimpleNamespace(model=inner),
        model_config=SimpleNamespace(
            requires_request_token_history=requires_history,
            is_multimodal_active=False,
        ),
        is_generation=is_generation,
    )
    with mock.patch.object(prefill_graph, "get_prefill_token_buckets", return_value=[]):
        return PrefillGraph(
            model_runner=model_runner,
            attn_backend=object(),
            token_to_kv_pool=object(),
            input_buffers=object(),
            config=config,
            memory_saver_adapter=TorchMemorySaverAdapter.create(
                enable=False, device="cpu"
            ),
        )


def _ctx(rows, *, bs=1, num_extends=1, **fields):
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        forward_mode=ForwardMode.EXTEND,
        bs=bs,
        input_num_tokens=rows,
        num_extends=num_extends,
        output_layout=ForwardOutputLayout(bs, bs, bs, bs),
    )
    for name, value in fields.items():
        setattr(ctx, name, value)
    return ctx


class TestRowTileResolution:
    def test_a_row_tiled_inner_model_sets_the_tile(self):
        graph = _graph(_TiledInner())
        assert graph._eager_row_tile == _ROW_TILES
        # Without prefill graphs to capture, the eager extends still pad.
        assert graph.disable

    @pytest.mark.parametrize(
        "inner",
        [_TiledInner(), SimpleNamespace(embed_tokens=lambda ids: ids)],
    )
    def test_without_the_flag_nothing_pads(self, inner):
        graph = _graph(inner, enable_eager_prefill_padding=False)
        assert graph._eager_row_tile is None
        assert graph.eager_padded_rows(_ctx(7500), None, {}) is None

    @pytest.mark.parametrize(
        "inner,overrides",
        [
            # A model without the hook, or without an armed fast path.
            (SimpleNamespace(embed_tokens=lambda ids: ids), {}),
            (_TiledInner(row_tile=None), {}),
            (_TiledInner(), {"pp_size": 2}),
            (_TiledInner(), {"data_parallel_size": 2}),
            (_TiledInner(), {"model_is_mrope": True}),
            (_TiledInner(), {"is_generation": False}),
            # A history embedding the padded forward does not supply.
            (_TiledInner(), {"requires_history": True}),
        ],
    )
    def test_the_flag_refuses_forwards_it_cannot_pad(self, inner, overrides):
        with pytest.raises(ValueError, match="--enable-eager-prefill-padding"):
            _graph(inner, **overrides)

    def test_the_flag_refuses_a_narrowing_model(self):
        with (
            mock.patch.object(
                prefill_graph, "narrowing_prefill_model", return_value=object()
            ),
            pytest.raises(ValueError, match="--enable-eager-prefill-padding"),
        ):
            _graph(_TiledInner())


class TestEagerPaddedRows:
    @staticmethod
    def _rows(rows, row_tile=_ROW_TILES, multimodal=None, kwargs=None, **ctx):
        graph = PrefillGraph.__new__(PrefillGraph)
        graph._eager_row_tile = row_tile
        return graph.eager_padded_rows(_ctx(rows, **ctx), multimodal, kwargs or {})

    @pytest.mark.parametrize(
        "rows,expected",
        [
            (1800, 2048),
            (7500, 8192),
            # The filler may be an eighth of the padded rows, as a bucket replay's.
            (7168, 8192),
            (7167, None),
            (15000, 16384),
            # Whole tiles already, or nothing to run.
            (8192, None),
            (0, None),
            # Past the model's row cap.
            (16400, None),
        ],
    )
    def test_rows_pad_to_the_next_whole_tile(self, rows, expected):
        assert self._rows(rows) == expected

    def test_the_cap_is_the_models(self):
        assert self._rows(7500, row_tile=_ROW_TILES._replace(max_rows=4096)) is None
        small = PrefillRowTiles(tile=8, tile_from_rows=0, coarse_tile=8, max_rows=4096)
        assert self._rows(250, row_tile=small) == 256

    @pytest.mark.parametrize(
        "rows,expected",
        [
            # Below 4096 rows, whole 2048-row tiles only.
            (1800, 2048),
            (3000, None),
            (3900, 4096),
            # From 4096 rows, whole 256-row tiles.
            (5000, 5120),
            (8000, 8192),
            (4352, None),
        ],
    )
    def test_a_finer_tile_from_some_rows(self, rows, expected):
        row_tile = PrefillRowTiles(
            tile=256, tile_from_rows=4096, coarse_tile=2048, max_rows=16384
        )
        assert self._rows(rows, row_tile=row_tile) == expected

    @pytest.mark.parametrize(
        "case",
        [
            dict(row_tile=None),
            # A decode request in the batch.
            dict(bs=2, num_extends=1),
            dict(query_shard=object()),
            dict(draft_narrowing=object()),
            dict(multimodal=object()),
            dict(kwargs={"input_embeds": torch.zeros(7500, 2)}),
        ],
    )
    def test_only_plain_pure_extends_pad(self, case):
        assert self._rows(7500, **case) is None


class TestRunEagerPadded:
    def test_runs_the_padded_rows_and_scores_the_real_ones(self, monkeypatch):
        inner = _TiledInner()
        graph = _graph(inner)
        events = []
        graph.attn_backend = SimpleNamespace(
            prepare_prefill_metadata=lambda *args, **kwargs: events.append(
                ("prepare", args, kwargs)
            )
        )
        graph._expert_load_rows = SimpleNamespace(
            mark_padded=lambda **rows: events.append(("mark", rows)),
            clear=lambda: events.append(("clear",)),
        )
        graph.text_model.lm_head = object()

        def logits_processor(*args):
            events.append(("logits", args))
            return "logits"

        graph.text_model.logits_processor = logits_processor
        monkeypatch.setattr(
            prefill_graph,
            "LogitsMetadata",
            SimpleNamespace(from_forward_context=lambda ctx: ("metadata", ctx)),
        )
        ctx = _ctx(5)
        input_ids = torch.arange(10, 15)
        positions = torch.arange(3, 8)

        output = graph.run_eager_padded(ctx, input_ids, positions, 8)

        (call,) = inner.calls
        # The filler rows: input id 1, position 0, zero embeddings.
        torch.testing.assert_close(
            call.input_ids, torch.tensor([10, 11, 12, 13, 14, 1, 1, 1])
        )
        torch.testing.assert_close(
            call.positions, torch.tensor([3, 4, 5, 6, 7, 0, 0, 0])
        )
        torch.testing.assert_close(call.input_embeds[:5], inner.embed_tokens(input_ids))
        torch.testing.assert_close(call.input_embeds[5:], torch.zeros(3, 2))
        # The forward runs over the padded rows; breaks see the real ones.
        assert (call.ctx_rows, call.valid_rows, call.ambient) == (8, 5, ctx)
        assert (ctx.input_num_tokens, current_valid_rows()) == (5, None)
        assert current_forward_ctx() is None
        assert events[:3] == [
            ("prepare", (8, 1, ForwardMode.EXTEND), {"capture": False}),
            (
                "mark",
                {
                    "padded_global_num_tokens": [8] * 8,
                    "live_global_num_tokens": [5] * 8,
                },
            ),
            ("clear",),
        ]
        # The logits tail sees the real rows only.
        assert output == "logits"
        kind, (ids, hidden, lm_head, metadata, aux) = events[3]
        assert kind == "logits" and lm_head is graph.text_model.lm_head
        assert metadata == ("metadata", ctx)
        assert ids is input_ids
        expected = inner.embed_tokens(input_ids) * 2 + 1
        torch.testing.assert_close(hidden, expected)
        (aux_hidden,) = aux
        torch.testing.assert_close(aux_hidden, expected * 3)


def test_executor_runs_padded_eager_extends_through_the_graph_owner():
    events = []
    ctx = _ctx(5)
    executor = object.__new__(ModelExecutor)
    executor.config = SimpleNamespace(
        pp_size=1, data_parallel_size=1, model_is_mrope=False
    )
    executor._active_positions_override = None
    executor._active_multimodal_context = None
    executor.runtime_states = SimpleNamespace(has_request_token_history=False)
    executor.input_buffers = SimpleNamespace(
        input_ids_buf=torch.arange(10, 20),
        positions_buf=torch.arange(10),
        ngram_model_kwargs=lambda _: {},
    )
    executor.attn_backend = SimpleNamespace(
        prepare_prefill_metadata=lambda *_, **__: events.append("prepare")
    )
    executor.model_runner = SimpleNamespace(
        forward=lambda *_, **__: events.append("eager")
    )

    def eager_padded_rows(live_ctx, multimodal_context, model_kwargs):
        assert live_ctx is ctx
        assert (multimodal_context, model_kwargs) == (None, {})
        return 8

    def run_eager_padded(live_ctx, input_ids, positions, padded_rows):
        events.append(("padded", padded_rows))
        assert live_ctx is ctx
        torch.testing.assert_close(input_ids, torch.arange(10, 15))
        torch.testing.assert_close(positions, torch.arange(5))
        return "logits"

    executor.prefill_graph = SimpleNamespace(
        select_buckets=lambda *_: None,
        eager_padded_rows=eager_padded_rows,
        run_eager_padded=run_eager_padded,
    )
    assert executor._run_target_forward(ctx) == "logits"
    assert events == [("padded", 8)]
