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

"""CPU tests for the Kimi-K3 residual stream that stays row-sharded across layers."""

import functools
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed_kernel.thirdparty.cuda.attn_res import owned_row_share  # noqa: E402

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.prefill_graph import PrefillRowTiles  # noqa: E402
from tokenspeed.runtime.execution.query_shard import scatter_count  # noqa: E402
from tokenspeed.runtime.models import kimi_k3, kimi_k3_comm  # noqa: E402

_ROWS = 16
_HIDDEN = 4


def _extend_ctx() -> SimpleNamespace:
    return SimpleNamespace(forward_mode=ForwardMode.EXTEND)


def _peer_rows(rank: int) -> torch.Tensor:
    return torch.full((_ROWS // 8, _HIDDEN), float(rank + 1))


def _fake_all_gather(calls):
    """Gather as if every peer q held rows filled with q + 1."""

    def all_gather(tensor, group, dim=0, backend=None):
        del backend
        assert dim == 0
        calls.append((tensor, group))
        return torch.cat([_peer_rows(q) for q in range(8)])

    return all_gather


def _spec(block_residual, write_idx=-1):
    weight = torch.ones(_HIDDEN)
    return kimi_k3._AttnResMixSpec(
        block_residual=block_residual,
        res_weight=weight,
        rms_weight=weight,
        eps=1e-6,
        out_norm_weight=weight,
        out_norm_eps=1e-6,
        num_valid_blocks=2,
        block_write_idx=write_idx,
        next_weight=None,
        gather_next_projection=False,
    )


def test_stream_records_owned_rows_and_gathers_them_back():
    rank = 3
    blocks = torch.zeros((4, _ROWS, _HIDDEN))
    stream = kimi_k3._ShardedResidualStream("group", rank, 8, _ROWS)
    assert (stream.local_rows, stream.first_row) == (2, 6)
    own = _peer_rows(rank)
    activation = torch.randn(_ROWS, _HIDDEN)

    qkv_a = torch.randn(_ROWS, 3)
    stream.next_mix = _spec(blocks, write_idx=2)
    assert stream.finish((own, activation, qkv_a), blocks) is own
    assert stream.sharded and stream.activation is activation
    assert stream.projection is qkv_a
    assert stream.sharded_blocks == [2]
    blocks[2, 6:8] = own

    calls = []
    with mock.patch.object(kimi_k3_comm, "all_gather", _fake_all_gather(calls)):
        full = stream.unshard(own, blocks)
    expected = torch.cat([_peer_rows(q) for q in range(8)])
    torch.testing.assert_close(full, expected)
    torch.testing.assert_close(blocks[2], expected)
    assert torch.count_nonzero(blocks[(0, 1, 3),]) == 0
    assert [group for _, group in calls] == ["group", "group"]
    torch.testing.assert_close(calls[1][0], own)
    assert not stream.sharded and stream.activation is None
    assert stream.projection is None
    assert stream.sharded_blocks == []

    # A full-row output leaves nothing to gather but the owned snapshots.
    stream.next_mix = _spec(blocks, write_idx=1)
    stream.finish((own, activation, None), blocks)
    calls.clear()
    full_output = torch.randn(_ROWS, _HIDDEN)
    with mock.patch.object(kimi_k3_comm, "all_gather", _fake_all_gather(calls)):
        assert stream.finish(full_output, blocks) is full_output
    assert len(calls) == 1 and not stream.sharded and stream.activation is None
    torch.testing.assert_close(blocks[1], expected)

    # Unsharded residuals are returned as they are.
    with mock.patch.object(kimi_k3_comm, "all_gather", side_effect=AssertionError):
        assert stream.unshard(full_output, blocks) is full_output


def _moe_layer(comm, moe, *, writes_block):
    weight = torch.ones(_HIDDEN)
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
    return SimpleNamespace(
        is_block_write_layer=writes_block,
        block_write_idx=2,
        prev_valid_blocks=2,
        self_attention_res_proj=SimpleNamespace(weight=weight),
        self_attention_res_norm=norm,
        input_layernorm=norm,
        self_attn=mock.Mock(return_value=torch.zeros(_ROWS, _HIDDEN)),
        mapping=Mapping(rank=0, world_size=8, attn_tp_size=8),
        mlp_res_proj=SimpleNamespace(weight=weight),
        mlp_res_norm=norm,
        post_attention_layernorm=norm,
        is_moe_layer=True,
        block_sparse_moe=moe,
        k3_comm=comm,
        comm_manager=SimpleNamespace(get_num_tokens=lambda _: (_ROWS, _ROWS)),
        _prepare_next_fallback_attnres_partial=mock.Mock(),
        _next_fallback_attnres_partial_args=mock.Mock(return_value=None),
    )


@pytest.mark.parametrize("gathering", (False, True))
@pytest.mark.parametrize("writes_block", (False, True))
def test_premixed_layer_skips_its_input_mix_and_passes_the_next_one(
    writes_block, gathering
):
    blocks = torch.zeros((4, _ROWS, _HIDDEN))
    activation = torch.randn(_ROWS, _HIDDEN)
    residual = _peer_rows(5)
    shard, mixed = _peer_rows(5) * 2, torch.randn(_ROWS, _HIDDEN)
    next_residual, next_activation = _peer_rows(5) * 3, torch.randn(_ROWS, _HIDDEN)
    moe = mock.Mock(spec=kimi_k3.KimiLinearMoE)
    next_qkv = torch.randn(_ROWS, 3)
    moe.return_value = (next_residual, next_activation, next_qkv)
    moe.native_latent_moe = None
    pending = object()
    comm = SimpleNamespace(
        acquire_projection_output=mock.Mock(return_value=torch.zeros(_ROWS, _HIDDEN)),
        row_windows=mock.Mock(return_value=None),
        take_published=mock.Mock(return_value=None),
        mix_for_moe=mock.Mock(
            return_value=(shard, mixed, pending) if gathering else (shard, mixed)
        ),
        reduce_for_attnres=mock.Mock(side_effect=AssertionError("reduced twice")),
    )
    published = object()
    comm.take_published.return_value = published
    layer = _moe_layer(comm, moe, writes_block=writes_block)
    stream = kimi_k3._ShardedResidualStream("group", 5, 8, _ROWS)
    stream.sharded, stream.activation = True, activation
    precomputed = torch.randn(_ROWS, 3)
    stream.projection = precomputed
    stream.next_mix = _spec(blocks, write_idx=3)

    with mock.patch.object(
        kimi_k3, "_apply_attn_res", side_effect=AssertionError("mixed twice")
    ):
        prefix, history = kimi_k3.KimiLinearDecoderLayer._forward_fused_attnres_graph(
            layer, torch.empty(0), residual, _extend_ctx(), blocks, stream, None
        )

    assert layer.self_attn.call_args.kwargs["hidden_states"] is activation
    assert layer.self_attn.call_args.kwargs["precomputed_qkv_a"] is precomputed
    assert comm.acquire_projection_output.call_args.args[0] is activation
    assert comm.mix_for_moe.call_args.args[1] is (None if writes_block else residual)
    assert comm.mix_for_moe.call_args.kwargs["residual_is_sharded"] is True
    # The attention partial's publication record reaches its scatter.
    comm.take_published.assert_called_once_with(comm.mix_for_moe.call_args.args[0])
    assert comm.mix_for_moe.call_args.kwargs["published"] is published
    # Too few rows for the MoE's row-sharded inputs: the mix gathers in place.
    assert comm.mix_for_moe.call_args.kwargs["defer_gather"] is False
    assert moe.call_args.kwargs["attention_gather"] is (pending if gathering else None)
    assert moe.call_args.args[:2] == (mixed, shard)
    assert moe.call_args.kwargs["prefix_is_sharded"] is True
    assert moe.call_args.kwargs["next_mix"] is stream.next_mix
    assert prefix is next_residual and history is blocks
    assert stream.sharded and stream.activation is next_activation
    assert stream.projection is next_qkv
    assert stream.sharded_blocks == [3]


def test_declined_sharded_mix_gathers_before_the_ordinary_reduce():
    blocks = torch.zeros((4, _ROWS, _HIDDEN))
    residual = _peer_rows(2)
    reduced, delta = torch.randn(_ROWS, _HIDDEN), torch.randn(_ROWS, _HIDDEN)
    output = torch.randn(_ROWS, _HIDDEN)
    moe = mock.Mock(spec=kimi_k3.KimiLinearMoE, return_value=output)
    moe.native_latent_moe = None
    comm = SimpleNamespace(
        acquire_projection_output=mock.Mock(return_value=torch.zeros(_ROWS, _HIDDEN)),
        row_windows=mock.Mock(return_value=None),
        take_published=mock.Mock(return_value=None),
        mix_for_moe=mock.Mock(return_value=None),
        reduce_and_mix=mock.Mock(return_value=None),
        reduce_for_attnres=mock.Mock(return_value=(reduced, delta)),
    )
    layer = _moe_layer(comm, moe, writes_block=False)
    stream = kimi_k3._ShardedResidualStream("group", 2, 8, _ROWS)
    stream.sharded, stream.activation = True, torch.randn(_ROWS, _HIDDEN)
    stream.sharded_blocks = [1]
    stream.next_mix = _spec(blocks)
    calls = []
    mlp_input = torch.randn(_ROWS, _HIDDEN)

    with (
        mock.patch.object(kimi_k3_comm, "all_gather", _fake_all_gather(calls)),
        mock.patch.object(kimi_k3, "_apply_attn_res", return_value=mlp_input) as mix,
    ):
        prefix, _ = kimi_k3.KimiLinearDecoderLayer._forward_fused_attnres_graph(
            layer, torch.empty(0), residual, _extend_ctx(), blocks, stream, None
        )

    everyone = torch.cat([_peer_rows(q) for q in range(8)])
    torch.testing.assert_close(comm.reduce_for_attnres.call_args.args[1], everyone)
    torch.testing.assert_close(blocks[1], everyone)
    assert mix.call_count == 1 and mix.call_args.args[0] is reduced
    assert moe.call_args.args[:2] == (mlp_input, reduced)
    assert moe.call_args.kwargs["prefix_is_sharded"] is False
    assert prefix is output
    assert not stream.sharded and stream.activation is None
    assert stream.sharded_blocks == []


class _FakeLayer:
    def __init__(self, index, rank, write_idx=-1):
        self.index = index
        self.rank = rank
        self.write_idx = write_idx
        self.seen = []

    def pre_attention_mix(self, block_residual, rows):
        assert rows == _ROWS
        return SimpleNamespace(name=("pre", self.index), block_write_idx=self.write_idx)

    def __call__(
        self, positions, prefix_sum, ctx, block_residual, residual_stream=None
    ):
        if residual_stream is None:
            self.seen.append((prefix_sum, None))
            return prefix_sum + 1, block_residual
        self.seen.append((prefix_sum, residual_stream.next_mix))
        if residual_stream.next_mix is None:
            full = torch.full((_ROWS, _HIDDEN), float(self.index + 1))
            return residual_stream.finish(full, block_residual), block_residual
        own = _peer_rows(self.rank) * (self.index + 1)
        return (
            residual_stream.finish(
                (own, torch.full((_ROWS, _HIDDEN), float(self.index)), None),
                block_residual,
            ),
            block_residual,
        )


def test_backbone_captures_gathered_rows_and_returns_the_premixed_output():
    rank = 6
    layers = [_FakeLayer(index, rank) for index in range(3)]
    stream = kimi_k3._ShardedResidualStream("group", rank, 8, _ROWS)
    model = SimpleNamespace(
        _embed=lambda input_ids: torch.zeros((_ROWS, _HIDDEN)),
        config=SimpleNamespace(num_hidden_layers=3, attn_res_block_size=2),
        pp_start_layer=0,
        pp_end_layer=3,
        mapping=SimpleNamespace(is_last_pp_rank=True),
        layers=layers,
        layers_to_capture=[],
        dflash_aux_stream="prefix",
        eagle3_layers_to_capture=(2,),
        decode_final=None,
        decode_chain=None,
        peer_weights=None,
        _output_attn_res_mix=lambda block_residual: SimpleNamespace(
            name=("output",), block_write_idx=-1
        ),
    )
    calls = []
    with (
        mock.patch.object(
            kimi_k3.KimiLinearModel, "_sharded_residual_stream", return_value=stream
        ),
        mock.patch.object(kimi_k3_comm, "all_gather", _fake_all_gather(calls)),
        mock.patch.object(
            kimi_k3, "_apply_attn_res", side_effect=AssertionError("mixed twice")
        ),
    ):
        hidden, aux = kimi_k3.KimiLinearModel.forward(
            model,
            torch.zeros(_ROWS, dtype=torch.long),
            positions=None,
            ctx=SimpleNamespace(dspark_context_producer=None),
        )

    assert [mix.name for _, mix in (layer.seen[0] for layer in layers)] == [
        ("pre", 1),
        ("pre", 2),
        ("output",),
    ]
    # Layer 1 receives layer 0's owned rows; the capture after it gathers them.
    torch.testing.assert_close(layers[1].seen[0][0], _peer_rows(rank))
    assert len(aux) == 1 and len(calls) == 1
    torch.testing.assert_close(calls[0][0], _peer_rows(rank) * 2)
    torch.testing.assert_close(aux[0], torch.cat([_peer_rows(q) for q in range(8)]))
    torch.testing.assert_close(hidden, torch.full((_ROWS, _HIDDEN), 2.0))
    assert hidden.data_ptr() != stream.activation.data_ptr()


def _tap_model(layers, taps, aux_stream):
    return SimpleNamespace(
        _embed=lambda input_ids: torch.zeros((_ROWS, _HIDDEN)),
        config=SimpleNamespace(num_hidden_layers=3, attn_res_block_size=2),
        pp_start_layer=0,
        pp_end_layer=3,
        mapping=SimpleNamespace(is_last_pp_rank=True),
        layers=layers,
        layers_to_capture=[1],
        dflash_aux_stream=aux_stream,
        eagle3_layers_to_capture=(),
        decode_final=None,
        decode_chain=None,
        peer_weights=None,
        output_attn_res_proj=None,
        output_attn_res_norm=None,
        norm=None,
        _output_attn_res_mix=lambda block_residual: SimpleNamespace(
            name=("output",), block_write_idx=-1
        ),
        _capture_tap=lambda ctx, layer_idx, prefix, blocks, projected, aux: (
            taps.append((layer_idx, prefix.clone(), blocks[0].clone()))
        ),
    )


def test_backbone_ends_the_stream_at_the_first_attnres_tap():
    rank = 2
    layers = [
        _FakeLayer(0, rank),
        _FakeLayer(1, rank, write_idx=0),
        _FakeLayer(2, rank),
    ]
    stream = kimi_k3._ShardedResidualStream("group", rank, 8, _ROWS)
    everyone = torch.cat([_peer_rows(q) for q in range(8)])
    taps = []
    model = _tap_model(layers, taps, "attn_res")

    def output_mix(prefix, blocks, *args, **kwargs):
        return prefix

    calls = []
    with (
        mock.patch.object(
            kimi_k3.KimiLinearModel, "_sharded_residual_stream", return_value=stream
        ),
        mock.patch.object(kimi_k3_comm, "all_gather", _fake_all_gather(calls)),
        mock.patch.object(kimi_k3, "_apply_attn_res", side_effect=output_mix),
    ):
        hidden, _ = kimi_k3.KimiLinearModel.forward(
            model,
            torch.zeros(_ROWS, dtype=torch.long),
            positions=None,
            ctx=SimpleNamespace(dspark_context_producer=None),
        )

    assert [layer.seen[0][1] for layer in layers[1:]] == [None, None]
    assert layers[0].seen[0][1].name == ("pre", 1)
    # The tapped layer reads layer 0's owned rows and returns every row.
    torch.testing.assert_close(layers[1].seen[0][0], _peer_rows(rank))
    # Only the snapshot slot the stream left row-sharded is gathered.
    assert len(calls) == 1
    tap_layer, tap_prefix, tap_block = taps[0]
    assert len(taps) == 1 and tap_layer == 1
    torch.testing.assert_close(tap_prefix, torch.full((_ROWS, _HIDDEN), 2.0))
    torch.testing.assert_close(tap_block, everyone)
    torch.testing.assert_close(hidden, torch.full((_ROWS, _HIDDEN), 3.0))
    assert not stream.sharded and stream.sharded_blocks == []


def test_prefix_taps_gather_the_residual_and_keep_the_stream():
    rank = 2
    layers = [_FakeLayer(index, rank) for index in range(3)]
    stream = kimi_k3._ShardedResidualStream("group", rank, 8, _ROWS)
    taps = []
    model = _tap_model(layers, taps, "prefix")
    calls = []
    with (
        mock.patch.object(
            kimi_k3.KimiLinearModel, "_sharded_residual_stream", return_value=stream
        ),
        mock.patch.object(kimi_k3_comm, "all_gather", _fake_all_gather(calls)),
        mock.patch.object(
            kimi_k3, "_apply_attn_res", side_effect=AssertionError("mixed twice")
        ),
    ):
        hidden, _ = kimi_k3.KimiLinearModel.forward(
            model,
            torch.zeros(_ROWS, dtype=torch.long),
            positions=None,
            ctx=SimpleNamespace(dspark_context_producer=None),
        )

    # Every layer keeps the stream and passes the next layer's (or the output's) mix.
    assert [layer.seen[0][1].name for layer in layers] == [
        ("pre", 1),
        ("pre", 2),
        ("output",),
    ]
    # The tap after layer 1 gathers its owned rows.
    assert len(calls) == 1
    torch.testing.assert_close(calls[0][0], _peer_rows(rank) * 2)
    tap_layer, tap_prefix, _ = taps[0]
    assert len(taps) == 1 and tap_layer == 1
    torch.testing.assert_close(tap_prefix, torch.cat([_peer_rows(q) for q in range(8)]))
    torch.testing.assert_close(hidden, torch.full((_ROWS, _HIDDEN), 2.0))
    assert hidden.data_ptr() != stream.activation.data_ptr()


def test_uneven_rows_split_by_ceiling_and_gather_through_the_row_junction():
    rows = 2047
    spans = [kimi_k3_comm.K3AttnComm.owned_span(rows, r) for r in range(8)]
    assert spans[0] == (0, 256) and spans[7] == (1792, 255)
    assert [first for first, _ in spans] == [256 * r for r in range(8)]
    assert kimi_k3_comm.K3AttnComm.owned_span(9, 6) == (9, 0)
    # The row junction's kernel splits the same way.
    for total in (9, rows, 8113):
        assert [kimi_k3_comm.K3AttnComm.owned_span(total, r) for r in range(8)] == [
            kimi_k3_comm.AttnResRowJunction.owned_rows(total, r) for r in range(8)
        ]
    stream = kimi_k3._ShardedResidualStream("group", 7, 8, rows)
    assert (stream.first_row, stream.owned_rows) == (1792, 255)

    full = torch.arange(rows, dtype=torch.float32)[:, None].expand(rows, _HIDDEN)
    gathered = []

    def gather(owned, total):
        gathered.append((owned.clone(), total))
        return full

    junction = SimpleNamespace(gather=gather)
    blocks = torch.zeros((2, rows, _HIDDEN))
    blocks[1, 1792:] = full[1792:]
    stream.sharded, stream.sharded_blocks = True, [1]
    with (
        mock.patch.object(kimi_k3_comm.K3AttnComm, "row_junction", junction),
        mock.patch.object(kimi_k3_comm, "all_gather", side_effect=AssertionError),
    ):
        prefix = stream.unshard(full[1792:].clone(), blocks)
    torch.testing.assert_close(prefix, full)
    assert prefix.data_ptr() != full.data_ptr()
    torch.testing.assert_close(blocks[1], full)
    assert [total for _, total in gathered] == [rows, rows]
    torch.testing.assert_close(gathered[1][0], full[1792:])


@pytest.mark.parametrize("ranks", (4, 8))
def test_owned_junction_widths_split_as_the_owned_row_junction(monkeypatch, ranks):
    """At its widths the stream keeps the owned-row junction's split, the first ranks one row up."""
    rows = 1023 if ranks == 8 else 1021
    monkeypatch.setattr(
        kimi_k3_comm.K3AttnComm,
        "attnres_junction",
        SimpleNamespace(
            ranks=ranks,
            max_rows=1024,
            owned_rows=lambda total, rank: owned_row_share(total, ranks, rank),
        ),
    )
    spans = [
        kimi_k3._ShardedResidualStream("group", r, ranks, rows) for r in range(ranks)
    ]
    counts = scatter_count(rows, ranks)
    assert [s.owned_rows for s in spans] == counts
    assert [s.first_row for s in spans] == [sum(counts[:r]) for r in range(ranks)]


@pytest.mark.parametrize("capturing", (False, True))
def test_stream_keeps_owned_junction_widths_in_captured_decode(capturing):
    attn = SimpleNamespace(dp_size=1, tp_size=8, tp_rank=4, tp_group=("tp",))
    moe = SimpleNamespace(tp_size=8, ep_size=1, tp_ep_group=("tp",))
    model = SimpleNamespace(
        mapping=SimpleNamespace(pp_size=1, attn=attn, moe=moe), norm=object()
    )

    def stream(rows):
        hidden = torch.empty((rows, _HIDDEN), device="meta")
        with (
            mock.patch.object(
                kimi_k3_comm,
                "current_platform",
                return_value=SimpleNamespace(is_cdna4=False),
            ),
            mock.patch.object(
                kimi_k3_comm.K3AttnComm,
                "row_junction",
                SimpleNamespace(max_rows=8192),
            ),
            mock.patch.object(
                kimi_k3_comm.K3AttnComm,
                "attnres_junction",
                SimpleNamespace(
                    ranks=8,
                    max_rows=1024,
                    owned_rows=lambda rows, rank: owned_row_share(rows, 8, rank),
                ),
            ),
            mock.patch.object(kimi_k3, "get_is_capture_mode", return_value=capturing),
        ):
            return kimi_k3.KimiLinearModel._sharded_residual_stream(model, hidden)

    assert stream(511) is None
    for rows in (512, 1024):
        accepted = stream(rows)
        assert (accepted.rows, accepted.local_rows) == (rows, rows // 8)
    # Past the owned-row widths only an eager prefill takes the row junction.
    assert (stream(1025) is None) is capturing


@pytest.mark.parametrize("cdna4", (True, False))
def test_stream_is_limited_to_tp8_prefill_rows(cdna4):
    group = ("tp",)
    attn = SimpleNamespace(dp_size=1, tp_size=8, tp_rank=4, tp_group=group)
    moe = SimpleNamespace(tp_size=8, ep_size=1, tp_ep_group=group)
    model = SimpleNamespace(
        mapping=SimpleNamespace(pp_size=1, attn=attn, moe=moe), norm=object()
    )

    def stream(rows, junction_rows=8192, **changes):
        hidden = torch.empty((rows, _HIDDEN), device="meta")
        junction = (
            None if junction_rows is None else SimpleNamespace(max_rows=junction_rows)
        )
        mapping = SimpleNamespace(
            pp_size=changes.get("pp_size", 1),
            attn=SimpleNamespace(**{**vars(attn), **changes.get("attn", {})}),
            moe=SimpleNamespace(**{**vars(moe), **changes.get("moe", {})}),
        )
        with (
            mock.patch.object(
                kimi_k3_comm,
                "current_platform",
                return_value=SimpleNamespace(is_cdna4=cdna4),
            ),
            mock.patch.object(
                kimi_k3_comm.K3AttnComm, "row_junction", None if cdna4 else junction
            ),
            mock.patch.object(kimi_k3, "get_is_capture_mode", return_value=False),
        ):
            return kimi_k3.KimiLinearModel._sharded_residual_stream(
                SimpleNamespace(mapping=mapping, norm=model.norm), hidden
            )

    accepted = stream(8192)
    assert (accepted.group, accepted.first_row, accepted.local_rows) == (
        group,
        4096,
        1024,
    )
    rejected = [
        stream(1016),
        stream(2048, pp_size=2),
        stream(2048, attn={"dp_size": 2}),
        stream(2048, attn={"tp_size": 4}),
        stream(2048, moe={"ep_size": 8}),
        stream(2048, moe={"tp_ep_group": ("other",)}),
    ]
    if cdna4:
        # The Iris mix takes 1024 to 16384 rows and needs equal shares.
        assert stream(1024).first_row == 512
        assert stream(16384).first_row == 8192
        rejected += [stream(2052), stream(16392)]
    else:
        # The row junction follows the staged all-reduce from 1025 rows, in any split.
        uneven = stream(8113)
        assert (uneven.first_row, uneven.owned_rows) == (4060, 1015)
        rejected += [stream(1024), stream(8200), stream(2048, junction_rows=None)]
    assert all(rejected_stream is None for rejected_stream in rejected)


def _iris_sharded_state():
    # The Iris package imports tokenspeed-iris, which only ROCm installs.
    module = pytest.importorskip(
        "tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded"
    )
    return module.IrisAllReduceShardedState


def test_prefill_pads_to_whole_kda_projection_tiles_only_on_the_iris_tail():
    """Prefill pads to the rows the Iris MoE tail projects the next KDA input
    for beside its gather, up to the rows that tail was prepared for; without
    it any row count serves."""
    group = ("tp",)
    attn = SimpleNamespace(dp_size=1, tp_size=8, tp_rank=2, tp_group=group)
    moe = SimpleNamespace(tp_size=8, ep_size=1, tp_ep_group=group)
    state = _iris_sharded_state()
    tail = SimpleNamespace(
        sharded=SimpleNamespace(
            NEXT_PROJECTION_ROW_TILE=state.NEXT_PROJECTION_ROW_TILE,
            NEXT_PROJECTION_WHOLE_TILE=state.NEXT_PROJECTION_WHOLE_TILE,
            NEXT_PROJECTION_PARTIAL_MIN_ROWS=state.NEXT_PROJECTION_PARTIAL_MIN_ROWS,
            output=torch.empty((16384, 7168), device="meta"),
        )
    )

    def row_tile(states, **changes):
        mapping = SimpleNamespace(
            pp_size=1,
            attn=SimpleNamespace(**{**vars(attn), **changes.get("attn", {})}),
            moe=SimpleNamespace(**{**vars(moe), **changes.get("moe", {})}),
        )
        return kimi_k3.KimiLinearModel.prefill_row_tile(
            SimpleNamespace(mapping=mapping, iris_states=states)
        )

    tiles = row_tile({group: tail})
    assert tiles == PrefillRowTiles(
        tile=256, tile_from_rows=4096, coarse_tile=2048, max_rows=16384
    )
    # Every padded row count is one the tail projects beside its gather, and
    # the 256-row tiles start where the row-sharded MoE inputs do.
    assert tiles.tile_from_rows == kimi_k3._IRIS_MOE_ROW_INPUT_MIN_TOKENS
    for rows in range(1, 16385, 7):
        assert state.projects_next_rows(tiles.padded_rows(rows))
    # No Iris state (off gfx950), or one without the row-sharded MoE tail.
    assert row_tile({}) is None
    assert row_tile({group: SimpleNamespace(sharded=None)}) is None
    # A MoE that refuses owned rows never takes the row-sharded tail.
    assert row_tile({group: tail}, attn={"dp_size": 2}) is None
    assert row_tile({group: tail}, moe={"ep_size": 8}) is None


def test_kda_layer_hands_its_projection_to_the_tail_for_the_rows_it_takes():
    """The MoE tail projects the next KDA layer's input beside its gather for
    whole 2048-row tiles, and from 4096 rows for whole 256-row tiles unless a
    graph is captured; other rows leave it to the layer."""
    weight = torch.empty((6288, 7168), device="meta")
    attention = mock.Mock(spec=kimi_k3.KimiLinearKDA)
    attention.precomputable_projection_weight.return_value = weight
    norm = SimpleNamespace(weight=torch.ones(_HIDDEN), variance_epsilon=1e-6)
    layer = SimpleNamespace(
        self_attn=attention,
        k3_comm=SimpleNamespace(
            iris_state=SimpleNamespace(sharded=_iris_sharded_state())
        ),
        self_attention_res_proj=SimpleNamespace(weight=torch.ones(1, _HIDDEN)),
        self_attention_res_norm=norm,
        input_layernorm=norm,
        prev_valid_blocks=2,
        is_block_write_layer=False,
        block_write_idx=1,
    )

    def next_weight(rows):
        spec = kimi_k3.KimiLinearDecoderLayer.pre_attention_mix(
            layer, torch.zeros((4, rows, _HIDDEN)), rows
        )
        assert not spec.gather_next_projection
        return spec.next_weight

    for rows in (2048, 4096, 4352, 6144, 8192):
        assert next_weight(rows) is weight
    # Partial 2048-row tiles below 4096 rows, or not whole 256-row tiles.
    for rows in (1792, 2304, 3072, 4104, 8200):
        assert next_weight(rows) is None
    # A captured gather runs on the calling stream, with nothing beside it to
    # pay for partial tiles.
    with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
        for rows in (2048, 4096, 8192):
            assert next_weight(rows) is weight
        for rows in (4352, 5120, 7680):
            assert next_weight(rows) is None


@pytest.mark.parametrize("moe_ep_size", (1, 2))
def test_only_a_tp8_moe_takes_the_rows_the_attention_junction_keeps(
    monkeypatch, moe_ep_size
):
    """Under MoE EP the layer reduces every row, since that MoE refuses owned rows."""
    from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod

    rows, rank = 2047, 3
    first_row, owned_rows = kimi_k3_comm.AttnResRowJunction.owned_rows(rows, rank)
    launches = []

    class RecordingRowJunction(kimi_k3_comm.AttnResRowJunction):
        """The real ``serves`` and row split; the kernel launch only records itself."""

        def __init__(self):
            self.hidden_size, self.max_rows, self.rank = _HIDDEN, 8192, rank
            self.window_ctas = 106

        def __call__(self, partial, *args, scatter_columns, window_round):
            launches.append(scatter_columns)
            return torch.zeros_like(partial)

    staging = torch.zeros((rows, _HIDDEN), dtype=torch.bfloat16)
    monkeypatch.setattr(kimi_k3_comm.K3AttnComm, "staged_projection", ("tp", 8192))
    monkeypatch.setattr(kimi_k3_comm.K3AttnComm, "row_junction", RecordingRowJunction())
    monkeypatch.setattr(kimi_k3_comm.K3AttnComm, "attnres_junction", None)
    monkeypatch.setattr(
        kimi_k3_comm, "current_platform", lambda: SimpleNamespace(is_cdna4=False)
    )
    monkeypatch.setattr(
        kimi_k3_comm, "multimem_view", lambda count, hidden, group: staging[:count]
    )
    monkeypatch.setattr(
        kimi_k3_comm, "multimem_multicast_address", lambda partial, group: 0
    )
    # Every rank stages the same partial, so the switch sums eight of it.
    monkeypatch.setattr(
        kimi_k3_comm,
        "multimem_all_reduce_staged",
        lambda partial, group: partial.mul_(8),
    )
    mapping = Mapping(
        rank=rank,
        world_size=8,
        attn_tp_size=8,
        moe_tp_size=8 // moe_ep_size,
        moe_ep_size=moe_ep_size,
    )
    comm = kimi_k3_comm.K3AttnComm.__new__(kimi_k3_comm.K3AttnComm)
    comm.mapping, comm.hidden_size, comm.iris_state = mapping, _HIDDEN, None
    moe = mock.Mock(spec=kimi_k3.KimiLinearMoE, return_value=torch.empty(0))
    moe.native_latent_moe = None
    layer = _moe_layer(comm, moe, writes_block=False)
    layer.mapping = mapping
    layer.self_attn = mock.Mock(
        side_effect=lambda **kwargs: kwargs["projection_out"].fill_(1)
    )
    layer.self_attn.o_proj = SimpleNamespace(
        quant_method=UnquantizedLinearMethod(),
        weight=torch.empty((_HIDDEN, 2), dtype=torch.bfloat16),
        bias=None,
        reduce_results=False,
        input_is_parallel=True,
    )
    layer._next_attn_mix = None
    layer._next_attention_bank = functools.partial(
        kimi_k3.KimiLinearDecoderLayer._next_attention_bank, layer
    )
    residual = torch.randn((rows, _HIDDEN), dtype=torch.bfloat16)
    original = residual.clone()
    blocks = torch.randn((4, rows, _HIDDEN), dtype=torch.bfloat16)

    kimi_k3.KimiLinearDecoderLayer._forward_fused_attnres_graph(
        layer, torch.empty(0), residual, _extend_ctx(), blocks, None, None
    )

    mlp_input, prefix = moe.call_args.args
    if moe_ep_size == 1:
        # The junction keeps this rank's rows and stores their columns for the MoE.
        assert launches == [True]
        assert moe.call_args.kwargs["prefix_is_sharded"] is True
        assert prefix.shape == (owned_rows, _HIDDEN)
        assert prefix.data_ptr() == residual[first_row].data_ptr()
        return
    assert launches == []
    assert moe.call_args.kwargs["prefix_is_sharded"] is False
    # Every row of the residual, plus the attention output summed over the ranks.
    assert prefix is residual
    torch.testing.assert_close(prefix, original + 8)
    assert mlp_input.shape == (rows, _HIDDEN)


def test_mla_offers_its_bf16_qkv_a_rows_for_precomputation():
    from tokenspeed.runtime.models.kimi_k31 import KimiK31SparseMLAAttention

    weight = torch.empty((2112 + 1536, 7168), dtype=torch.bfloat16, device="meta")

    def offered(**changes):
        attention = SimpleNamespace(
            qkv_parallel=None,
            fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=weight),
            _fused_qkv_a_pad_rows=0,
            _qkv_a_width=2112,
        )
        vars(attention).update(changes)
        return KimiK31SparseMLAAttention.precomputable_qkv_a_weight(attention)

    rows = offered()
    assert rows.shape == (2112, 7168) and rows.data_ptr() == weight.data_ptr()
    assert offered(qkv_parallel=object()) is None
    assert offered(_fused_qkv_a_pad_rows=64) is None
    assert offered(_qkv_a_width=2048) is None
    assert (
        offered(
            fused_qkv_a_proj_with_mqa=SimpleNamespace(
                weight=weight.to(torch.float8_e4m3fn)
            )
        )
        is None
    )


def test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate():
    from tokenspeed.runtime.models import kimi_k31

    tokens, hidden_size = 4, 16
    hidden = torch.randn(tokens, hidden_size)
    weight = torch.randn(14 + 6, hidden_size)
    precomputed = torch.randn(tokens, 14)
    gate = torch.randn(tokens, 6)
    attn_output, output = torch.randn(tokens, 6), torch.randn(tokens, hidden_size)
    attention = SimpleNamespace(
        q_lora_rank=8,
        kv_lora_rank=4,
        qk_rope_head_dim=2,
        _qkv_a_width=14,
        fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=weight),
        qkv_gate_indexer_weight=None,
        fused_qk_layernorm=mock.Mock(),
        absorbed_weights_k_major=True,
        o_proj=SimpleNamespace(supports_fp8_group128_input=False),
        q_b_wq_b_weight=None,
        _takes_decode_front=mock.Mock(return_value=False),
        _sparse_attention=mock.Mock(return_value=attn_output),
        _gate_project_output=mock.Mock(return_value=output),
        _project_qkv_gate_a=mock.Mock(side_effect=AssertionError("projected twice")),
    )
    attention._attend = functools.partial(
        kimi_k31.KimiK31SparseMLAAttention._attend, attention
    )
    comm = SimpleNamespace(pre_attn_comm=lambda value, ctx: value)
    ctx = SimpleNamespace(num_extends=1)
    with mock.patch.object(
        kimi_k31, "kimi3_mla_gate_projection", return_value=gate
    ) as project_gate:
        result = kimi_k31.KimiK31SparseMLAAttention.forward(
            attention,
            torch.empty(0),
            hidden,
            ctx,
            comm,
            projection_out=None,
            precomputed_qkv_a=precomputed,
        )
    assert result is output
    assert project_gate.call_args.args == (hidden, weight, 14)
    norm = attention.fused_qk_layernorm.call_args.kwargs
    torch.testing.assert_close(norm["input_q_a"], precomputed[:, :8])
    torch.testing.assert_close(norm["input_kv_a"], precomputed[:, 8:12])
    assert norm["input_kv_a"].data_ptr() == precomputed[:, 8:].data_ptr()
    latent = attention._sparse_attention.call_args.args[3]
    assert latent.data_ptr() == precomputed[:, 8:].data_ptr() and latent.shape == (4, 6)
    assert attention._sparse_attention.call_args.args[6] is gate
    assert attention._gate_project_output.call_args.args[1] is None
    with pytest.raises(ValueError, match="plain BF16"):
        kimi_k31.KimiK31SparseMLAAttention.forward(
            attention,
            torch.empty(0),
            hidden,
            ctx,
            comm,
            block_scale=torch.ones(1),
            projection_out=None,
            precomputed_qkv_a=precomputed,
        )


def test_mla_forward_projects_the_gate_and_index_keys_in_one_gemm():
    from tokenspeed.runtime.models import kimi_k31

    tokens, hidden_size = 4, 16
    hidden = torch.randn(tokens, hidden_size)
    # [q_a | kv_a+rope | gate | indexer wk | weights_proj] rows.
    packed = torch.randn(14 + 6 + 3, hidden_size)
    precomputed = torch.randn(tokens, 14)
    attention = SimpleNamespace(
        q_lora_rank=8,
        kv_lora_rank=4,
        qk_rope_head_dim=2,
        _qkv_a_width=14,
        _gate_width=6,
        _indexer_output_size=3,
        fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=packed[:20]),
        qkv_gate_indexer_weight=packed,
        fused_qk_layernorm=mock.Mock(),
        absorbed_weights_k_major=True,
        o_proj=SimpleNamespace(supports_fp8_group128_input=False),
        q_b_wq_b_weight=None,
        _takes_decode_front=mock.Mock(return_value=False),
        _sparse_attention=mock.Mock(return_value=torch.randn(tokens, 6)),
        _gate_project_output=mock.Mock(return_value=torch.randn(tokens, hidden_size)),
        _project_qkv_gate_a=mock.Mock(side_effect=AssertionError("projected twice")),
    )
    attention._attend = functools.partial(
        kimi_k31.KimiK31SparseMLAAttention._attend, attention
    )
    comm = SimpleNamespace(pre_attn_comm=lambda value, ctx: value)
    projected = hidden @ packed[14:].T
    with mock.patch.object(
        kimi_k31, "kimi3_mla_gate_projection", return_value=projected
    ) as project:
        kimi_k31.KimiK31SparseMLAAttention.forward(
            attention,
            torch.empty(0),
            hidden,
            SimpleNamespace(num_extends=1),
            comm,
            projection_out=None,
            precomputed_qkv_a=precomputed,
        )
    assert project.call_args.args == (hidden, packed, 14)
    args = attention._sparse_attention.call_args.args
    # The value projection gates with the first columns; the indexer reads the rest.
    torch.testing.assert_close(args[6], projected[:, :6])
    torch.testing.assert_close(args[9], projected[:, 6:])
    assert args[9].data_ptr() == projected[:, 6:].data_ptr()


def test_kda_layer_takes_the_precomputed_projection():
    blocks = torch.zeros((4, _ROWS, _HIDDEN))
    activation = torch.randn(_ROWS, _HIDDEN)
    shard, mixed = _peer_rows(1) * 2, torch.randn(_ROWS, _HIDDEN)
    moe = mock.Mock(
        spec=kimi_k3.KimiLinearMoE, return_value=torch.randn(_ROWS, _HIDDEN)
    )
    moe.native_latent_moe = None
    comm = SimpleNamespace(
        acquire_projection_output=mock.Mock(return_value=torch.zeros(_ROWS, _HIDDEN)),
        row_windows=mock.Mock(return_value=None),
        take_published=mock.Mock(return_value=None),
        mix_for_moe=mock.Mock(return_value=(shard, mixed)),
        reduce_for_attnres=mock.Mock(side_effect=AssertionError("reduced twice")),
    )
    layer = _moe_layer(comm, moe, writes_block=False)
    layer.self_attn = mock.Mock(spec=kimi_k3.KimiLinearKDA)
    layer.self_attn.o_proj = None
    layer.self_attn.return_value = torch.zeros(_ROWS, _HIDDEN)
    stream = kimi_k3._ShardedResidualStream("group", 1, 8, _ROWS)
    projection = torch.randn(_ROWS, 5)
    stream.sharded, stream.activation, stream.projection = True, activation, projection
    stream.next_mix = _spec(blocks)
    with mock.patch.object(
        kimi_k3, "_apply_attn_res", side_effect=AssertionError("mixed twice")
    ):
        kimi_k3.KimiLinearDecoderLayer._forward_fused_attnres_graph(
            layer,
            torch.empty(0),
            _peer_rows(1),
            _extend_ctx(),
            blocks,
            stream,
            None,
        )
    kwargs = layer.self_attn.call_args.kwargs
    assert kwargs["precomputed_projection"] is projection
    assert "precomputed_qkv_a" not in kwargs


def test_kda_projection_slices_a_precomputed_projection():
    proj_local, head_dim, heads = 8, 4, 2
    used = 4 * proj_local + head_dim + heads
    projection = torch.randn(3, used + 2)
    attention = SimpleNamespace(
        local_num_heads=heads,
        head_dim=head_dim,
        qkvgb_proj=SimpleNamespace(
            used_rows=used,
            fp8_channel_quant=False,
            fp8_block_quant=False,
            side_effect=AssertionError("projected twice"),
        ),
        qkv_parallel=None,
    )
    attention.local_num_heads = proj_local // head_dim
    attention._split_qkvfab = functools.partial(
        kimi_k3.KimiLinearKDA._split_qkvfab, attention
    )
    mixed_qkv, gate, f_a, beta = kimi_k3.KimiLinearKDA._project_qkvfab(
        attention, torch.randn(3, 6), None, None, projection
    )
    assert mixed_qkv.data_ptr() == projection.data_ptr()
    torch.testing.assert_close(mixed_qkv, projection[:, : 3 * proj_local])
    torch.testing.assert_close(gate, projection[:, 3 * proj_local : 4 * proj_local])
    torch.testing.assert_close(f_a, projection[:, 4 * proj_local : 4 * proj_local + 4])
    torch.testing.assert_close(beta, projection[:, 4 * proj_local + 4 : used])
    with pytest.raises(ValueError, match="AttnRes partials"):
        kimi_k3.KimiLinearKDA._project_qkvfab(
            attention, torch.randn(3, 6), None, (None,) * 6, projection
        )


def test_kda_offers_only_its_bf16_merged_projection():
    weight = torch.empty((6288, 7168), dtype=torch.bfloat16, device="meta")

    def offered(qkv_parallel=None, **merged_changes):
        merged = kimi_k3.KimiKDAMergedProj.__new__(kimi_k3.KimiKDAMergedProj)
        torch.nn.Module.__init__(merged)
        merged.fp8_block_quant = False
        merged.fp8_channel_quant = False
        merged.quant_method = None
        merged.weight = torch.nn.Parameter(weight, requires_grad=False)
        for name, value in merged_changes.items():
            setattr(merged, name, value)
        attention = SimpleNamespace(qkv_parallel=qkv_parallel, qkvgb_proj=merged)
        return kimi_k3.KimiLinearKDA.precomputable_projection_weight(attention)

    assert offered() is not None and offered().shape == (6288, 7168)
    assert offered(qkv_parallel=object()) is None
    assert offered(fp8_block_quant=True) is None
    assert offered(fp8_channel_quant=True) is None
    assert offered(quant_method=object()) is None
