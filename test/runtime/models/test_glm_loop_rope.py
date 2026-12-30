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

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.models.glm_loop_fixtures import CpuComm, _text_config
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tokenspeed.runtime.configs.glm_loop_config import GlmLoopConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    break_point,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.rotary_embedding import RotaryEmbedding
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import glm_loop
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

register_cuda_ci(
    est_time=15,
    suite="runtime-1gpu",
)


def _two_ropes(device: str) -> list[glm_loop.GlmLoopRotaryEmbedding]:
    """An attention and an index rotary embedding with unlike tables."""
    return [
        glm_loop.GlmLoopRotaryEmbedding(
            RotaryEmbedding(64, 64, 256, base, neox, torch.bfloat16), sections
        ).to(device)
        for base, neox, sections in (
            (10_000, False, (8, 12, 12)),
            (500, True, (16, 8, 8)),
        )
    ]


class _GatherCount(TorchDispatchMode):
    """Counts the reads of ``tables`` by an index."""

    def __init__(self, tables):
        super().__init__()
        self.tables = {table.data_ptr() for table in tables}
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.index.Tensor:
            self.count += args[0].data_ptr() in self.tables
        return func(*args, **(kwargs or {}))


@pytest.fixture(params=["target", "draft"])
def rope_model(request, monkeypatch):
    """A target or draft whose attention only reads its rotary embeddings, as
    ``(forward, ropes, reads)``. ``forward`` takes the positions; ``reads``
    collects ``(rope, first token, Rotary)``."""
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    ropes, reads = _two_ropes("cpu"), []
    config = GlmLoopConfig(
        text_config=_text_config(
            hidden_size=128,
            intermediate_size=128,
            hidden_act="silu",
            num_attention_heads=1,
            num_key_value_heads=1,
            n_routed_experts=None,
            rms_norm_eps=1e-6,
            loop_prelude_layers=1,
            loop_cycles=3,
        )
    ).text_config
    mapping = Mapping(rank=0, world_size=1)
    layer_cls = glm_loop.GlmLoopDecoderLayer
    monkeypatch.setattr(layer_cls, "resolve_mlp", lambda *args: torch.nn.Identity())
    monkeypatch.setattr(layer_cls, "forward_mlp", lambda self, hidden, *args: hidden)
    model_cls = {"target": glm_loop.GlmLoopModel, "draft": glm_loop.GlmLoopModelNextN}
    with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
        model = model_cls[request.param](config, mapping)

    def attend(attn, positions, hidden_states, *_, **__):
        # The indexer reads every row; the prefill and the decode rows of a
        # mixed round each take a prologue of their own.
        if attn.indexer is not None:
            rope = attn.indexer.rotary_emb
            reads.append((rope, 0, rope.as_rotary(positions)))
        split = hidden_states.shape[0] // 2
        for first, part in (
            (0, positions[..., :split]),
            (split, positions[..., split:]),
        ):
            rope = attn.attn_mqa.rotary_emb
            reads.append((rope, first, rope.as_rotary(part)))
        return hidden_states

    monkeypatch.setattr(glm_loop.GlmLoopAttention, "forward", attend)
    monkeypatch.setattr(glm_loop.GlmLoopAttention, "forward_repeat", attend)
    monkeypatch.setattr(
        glm_loop.GlmLoopModel,
        "_cross_loop_boundary",
        lambda self, producer, consumer, hidden, *_: (hidden, hidden, hidden),
    )
    monkeypatch.setattr(glm_loop, "_loop_window", lambda *args: None)
    layers = [model.decoder] if request.param == "draft" else model.layers
    for layer in layers:
        layer.comm_manager = CpuComm()
        layer.self_attn.attn_mqa.rotary_emb = ropes[0]
        layer.self_attn.indexer.rotary_emb = ropes[1]
        for repeat in layer.self_attn.loop_attn:
            repeat.rotary_emb = ropes[0]
    if request.param == "draft":
        monkeypatch.setattr(model, "eh_proj_input", lambda ids, positions, x: x)
        monkeypatch.setattr(model.eh_proj, "forward", lambda x: (x, None))
    else:
        model.loop_gates = torch.nn.ModuleList(
            torch.nn.Linear(128, 1, bias=False) for _ in range(3)
        )

    def forward(positions):
        rows = positions.shape[-1]
        ctx = ForwardContext(
            attn_backend=SimpleNamespace(
                sparse_topk=SimpleNamespace(prefill=None, decode=None)
            ),
            token_to_kv_pool=None,
            bs=1,
            num_extends=1,
            input_num_tokens=rows,
            forward_mode=ForwardMode.EXTEND,
            output_layout=ForwardOutputLayout(1, 1, 0, 1),
        )
        reads.clear()
        ids, hidden = torch.zeros(rows, dtype=torch.long), torch.zeros(rows, 128)
        if request.param == "draft":
            model(ids, positions, ctx, captured_hidden_states=hidden)
        else:
            model(ids, positions, ctx, input_embeds=hidden)

    return forward, ropes, reads


@torch.no_grad()
def test_a_forward_gathers_each_rope_once(rope_model):
    forward, ropes, reads = rope_model
    positions = torch.empty(3, 7, dtype=torch.int64)
    for seed in range(2):
        # The engine writes every step's positions into the same tensor.
        positions.random_(256, generator=torch.Generator().manual_seed(seed))
        with _GatherCount([rope.rope.cos_sin_cache for rope in ropes]) as gathers:
            forward(positions)
        assert gathers.count == len(ropes)
        assert {id(rope) for rope, *_ in reads} == {id(rope) for rope in ropes}
        for rope, first, rotary in reads:
            rows = rotary.positions.shape[0]
            own = rope.as_rotary(positions[:, first : first + rows])
            assert torch.equal(
                rotary.cos_sin_cache[rotary.positions], own.cos_sin_cache
            )
            assert (rotary.style, rotary.mrope) == (own.style, None)
            # Kernels compile again for a pointer of another alignment.
            assert rotary.positions.data_ptr() % 16 == 0
            assert rotary.cos_sin_cache.data_ptr() % 16 == 0


@torch.no_grad()
def test_a_forward_with_1d_positions_gathers_no_table(rope_model):
    forward, ropes, reads = rope_model
    positions = torch.arange(40, 47)
    with _GatherCount([rope.rope.cos_sin_cache for rope in ropes]) as gathers:
        forward(positions)
    assert gathers.count == 0 and reads
    for rope, first, rotary in reads:
        assert rotary.cos_sin_cache is rope.rope.cos_sin_cache
        assert rotary.positions.data_ptr() == positions[first:].data_ptr()


def test_gathered_rows_refuse_another_rope():
    rope, index_rope = _two_ropes("cpu")
    rows = glm_loop.GlmLoopRopeRows.gather(torch.zeros(3, 4).long(), rope, rope)
    assert rows.index_table is rows.table
    with pytest.raises(ValueError, match="no table for this rotary embedding"):
        index_rope.as_rotary(rows)


def test_gathered_rows_refuse_a_plain_slice():
    rope, _ = _two_ropes("cpu")
    rows = glm_loop.GlmLoopRopeRows.gather(torch.zeros(3, 4).long(), rope, rope)
    assert rows[..., 1:3].rows.tolist() == [0, 1]
    for tokens in (
        slice(1, 3),
        (),
        (..., slice(1, 3), 0),
        (..., 1),
        (..., slice(0, 4, 2)),
    ):
        with pytest.raises(TypeError, match="index the rows as"):
            rows[tokens]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="captures a graph")
@pytest.mark.parametrize("breakable", [False, True])
@torch.no_grad()
def test_replay_gathers_the_new_positions(breakable):
    ropes = _two_ropes("cuda")
    positions = torch.zeros(3, 9, dtype=torch.int64, device="cuda")
    outputs = torch.zeros(2, 9, 64, device="cuda")

    @break_point
    def read(rows, rope, output):
        rotary = rope.as_rotary(rows)
        return output.copy_(rotary.cos_sin_cache[rotary.positions])

    def forward(first):
        rows = glm_loop.GlmLoopRopeRows.gather(positions[:, first:], *ropes)
        for rope, output in zip(ropes, outputs, strict=True):
            # The prefill and the decode rows of a mixed round.
            read(rows[..., :2], rope, output[first : first + 2])
            read(rows[..., 2:], rope, output[first + 2 :])

    pool, storage, graphs = torch.cuda.graph_pool_handle(), {}, []
    for first in (0, 4):
        forward(first)
        if breakable:
            graph = BreakableCapture(
                pool=pool,
                handoff_storage=storage,
                memory_saver_adapter=TorchMemorySaverAdapter.create(
                    False, device="cuda"
                ),
                run_segments_while_capturing=True,
            )
            with graph:
                forward(first)
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                forward(first)
        # The next capture finds this graph's values in the pool.
        graph.replay()
        graphs.append((first, graph))
    # The graphs share a pool, and an eager forward runs between the replays.
    generator = torch.Generator("cuda").manual_seed(0)
    for first, graph in graphs * 2:
        positions.random_(256, generator=generator)
        forward(first)
        positions.random_(256, generator=generator)
        outputs.zero_()
        graph.replay()
        for rope, output in zip(ropes, outputs, strict=True):
            expected = rope.as_rotary(positions[:, first:]).cos_sin_cache
            assert torch.equal(output[first:], expected)
