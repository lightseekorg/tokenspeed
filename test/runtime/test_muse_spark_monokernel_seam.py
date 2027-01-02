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

"""The Muse Spark decode monokernel seam: which forwards take the kernels,
and which models the kernels serve. CPU only."""

from __future__ import annotations

import os
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.configs.muse_spark_config import (  # noqa: E402
    MuseSparkConfig,
)
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention  # noqa: E402
from tokenspeed.runtime.models import (  # noqa: E402
    muse_spark,
    muse_spark_monokernel,
)
from tokenspeed.runtime.models.muse_spark_monokernel import (  # noqa: E402
    HIDDEN,
    MAX_ROWS,
    NOT_TP8,
    OTHER_CONSTANTS,
    OTHER_KV,
    OTHER_SHAPES,
    SCALED_KV,
    CompiledLaunches,
    MuseSparkMonokernelLayer,
    MuseSparkMonokernelState,
    _launches,
    enable_decode_monokernels,
    hands_whole_rows,
    kv_reasons,
    model_reasons,
    projection_hand_off,
    reserve_monokernel_heap,
    row_lengths,
    takes_fronts,
    takes_monokernels,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402


def _ctx(mode: ForwardMode, bs: int, rows: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=bs,
        num_extends=bs if mode.is_extend() else 0,
        input_num_tokens=rows,
        forward_mode=mode,
        output_layout=ForwardOutputLayout(0, 0, bs, 1),
    )


def test_decode_steps_of_up_to_two_requests_take_the_kernels() -> None:
    """A launch computes the rows of one or two requests: a decode token
    each, or a speculative verify's tokens each, 16 rows at most. Prefill,
    more requests and wider verifies keep the regular path."""
    assert takes_monokernels(1, _ctx(ForwardMode.DECODE, 1, 1))
    assert takes_monokernels(4, _ctx(ForwardMode.DECODE, 1, 4))
    assert takes_monokernels(8, _ctx(ForwardMode.DECODE, 1, 8))
    # Two requests: two decode rows, or two 8-token verifies.
    assert takes_monokernels(2, _ctx(ForwardMode.DECODE, 2, 2))
    assert takes_monokernels(MAX_ROWS, _ctx(ForwardMode.DECODE, 2, MAX_ROWS))
    assert not takes_monokernels(MAX_ROWS + 2, _ctx(ForwardMode.DECODE, 2, 18))
    assert not takes_monokernels(3, _ctx(ForwardMode.DECODE, 3, 3))
    # One request's chain is at most CHAIN_ROWS: 16 rows of one request don't.
    assert not takes_monokernels(MAX_ROWS, _ctx(ForwardMode.DECODE, 1, MAX_ROWS))
    assert not takes_monokernels(1, _ctx(ForwardMode.EXTEND, 1, 1))
    assert not takes_monokernels(1, _ctx(ForwardMode.IDLE, 1, 1))


def test_each_request_split_of_the_same_rows_compiles_ahead_once() -> None:
    # 2 rows are two decode requests (chain 1) or one 2-token verify (chain 2),
    # 8 rows one 8-token verify or two 4-token ones: different binaries, each
    # compiled on every rank before its first launch, and only then.
    compiled = CompiledLaunches()
    for rows, chain in ((2, 1), (2, 2), (8, 8), (8, 4)):
        assert compiled.first(5, rows, chain, False, False)
    for rows, chain in ((2, 1), (2, 2), (8, 8), (8, 4)):
        assert not compiled.first(5, rows, chain, False, False)
    assert compiled.first(5, 2, 1, True, False)
    assert compiled.first(6, 2, 1, False, False)


def test_a_launch_that_stores_a_tap_compiles_ahead_once() -> None:
    # Storing a draft's tap is a compile-time argument of the kernel (TAP):
    # the same layer and rows with and without a tap are two binaries, so the
    # tapped one compiles on every rank before its first launch too.
    compiled = CompiledLaunches()
    assert compiled.first(60, 8, 8, False, False)
    assert compiled.first(60, 8, 8, False, True)
    assert not compiled.first(60, 8, 8, False, True)


def test_launches_between_fused_layers_hand_the_projection_on() -> None:
    """Past one row a launch whose next layer is fused writes that layer's
    q | k | v projection into the copy the next launch reads, and a launch
    after a fused layer reads its own there: layers 1 and 60 border the
    regular layers 0 and 61. One row keeps every projection in its launch."""
    fused = set(range(1, 61))
    proj = torch.arange(2 * 8 * 4, dtype=torch.int32).view(2, 8, 4)
    first_in, first_out = projection_hand_off(1, 8, fused, proj)
    assert first_in is None and first_out.data_ptr() == proj[0].data_ptr()
    mid_in, mid_out = projection_hand_off(2, 8, fused, proj)
    assert mid_in.data_ptr() == proj[0].data_ptr()
    assert mid_out.data_ptr() == proj[1].data_ptr()
    last_in, last_out = projection_hand_off(60, 8, fused, proj)
    assert last_in.data_ptr() == proj[0].data_ptr() and last_out is None
    # Every launch reads the copy the launch before it wrote.
    for i in range(2, 61):
        assert projection_hand_off(i, 8, fused, proj)[0].data_ptr() == (
            projection_hand_off(i - 1, 8, fused, proj)[1].data_ptr()
        )
    assert projection_hand_off(30, 1, fused, proj) == (None, None)


def test_a_launch_hands_whole_rows_where_the_model_reads_them() -> None:
    """Between two launches the residual stays owned columns; a launch
    gathers whole rows before a regular layer, and before a layer that a
    draft taps unless the launches store the taps themselves."""
    served = set(range(1, 61))
    assert not hands_whole_rows(5, served, frozenset(), False)
    assert hands_whole_rows(60, served, frozenset(), False)
    # A tapped layer whose taps the model captures (the launches store none,
    # for example because another tapped layer follows layer 0).
    assert hands_whole_rows(5, served, frozenset({1, 6}), False)
    assert not hands_whole_rows(5, served, frozenset({1, 6}), True)


def test_the_served_drafts_taps_are_stored_by_the_launches() -> None:
    """Muse Spark's DFlash2 draft names target layer outputs 1, 16, 30, 44
    and 59; the target captures the residual entering the next layer, so it
    taps layers 2, 17, 31, 45 and 60. Each follows a launching layer, so the
    launches store all five taps (one slot each, in layer order) and the
    launches before them keep the owned-columns hand-off."""
    fused = dict.fromkeys(range(1, 61))
    taps = [2, 17, 31, 45, 60]
    slots = MuseSparkMonokernelState.store_tap_slots(fused, taps)
    assert slots == {2: 0, 17: 1, 31: 2, 45: 3, 60: 4}
    served, tapped = set(fused), frozenset(taps)
    for before in (1, 16, 30, 44, 59):
        assert not hands_whole_rows(before, served, tapped, True)
    # Layer 60's output enters regular layer 61: whole rows either way.
    assert hands_whole_rows(60, served, tapped, True)


def test_a_tap_after_a_regular_layer_leaves_every_tap_to_the_capture() -> None:
    """Layer 1's entering residual comes from regular layer 0, which no launch
    stores: then the model's regular capture serves every tap, and the
    launches before the other tapped layers gather whole rows for it."""
    fused = dict.fromkeys(range(1, 61))
    taps = [1, 17, 31]
    assert MuseSparkMonokernelState.store_tap_slots(fused, taps) == {}
    assert hands_whole_rows(16, set(fused), frozenset(taps), False)


def test_a_verify_step_gives_each_row_its_token_length() -> None:
    """Verify metadata holds each request's length after the step; row t of
    a request's rows is its token at position seq - chain + t."""
    offsets = torch.arange(1 - MAX_ROWS, 1, dtype=torch.int32)
    seq_lens = torch.tensor([100, 7], dtype=torch.int32)
    assert row_lengths(seq_lens, offsets, 1, 8).tolist() == list(range(93, 101))
    # Two requests: each request's rows end at its own length.
    assert row_lengths(seq_lens, offsets, 2, 3).tolist() == [98, 99, 100, 5, 6, 7]
    # One decode row a request reads the metadata as is.
    assert row_lengths(seq_lens, offsets, 2, 1).tolist() == [100, 7]


def _text_config(**overrides) -> dict:
    """Muse Spark Open's decoder (four of its 62 layers)."""
    layer_types = ["sliding_attention", "full_attention"] * 2
    config = {
        "vocab_size": 202048,
        "hidden_size": 8192,
        "head_dim": 64,
        "num_attention_heads": 128,
        "num_key_value_heads": 16,
        "num_hidden_layers": len(layer_types),
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "final_logit_softcapping": 20.0,
        "qk_scale_factor": 5.4730064863875,
        "output_multiplier": 0.17677669529663687,
        "residual_gate_temperature": 0.3,
        "sliding_window": 2048,
        "layer_types": layer_types,
        "layer_rope_theta": [
            0.0 if t == "full_attention" else 500000.0 for t in layer_types
        ],
        "mlp_layer_types": ["sparse"] * len(layer_types),
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "moe_hidden_size": 4096,
        "moe_intermediate_size": 4096,
        "num_local_experts": 256,
        "num_experts_per_tok": 8,
        "num_shared_experts": 0,
        "routed_scaling_factor": 1.0,
    }
    config.update(overrides)
    return config


def _config(**overrides) -> MuseSparkConfig:
    return MuseSparkConfig(
        text_config=_text_config(**overrides),
        vision_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "layer_types": ["full_attention"],
            "layer_norm_eps": 1e-5,
            "merge_size": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "pos_emb_height": 2,
            "pos_emb_width": 2,
            "max_position_embeddings": 4,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "axial"},
            "hidden_act": "gelu",
        },
        audio_config={},
        image_token_id=200,
        video_token_id=201,
        audio_token_id=202,
        out_hidden_size=128,
        projector_hidden_size=64,
        projector_hidden_act="gelu",
    )


def _mapping(moe_tp: int, moe_ep: int) -> Mapping:
    return Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        attn_dp_size=1,
        dense_tp_size=8,
        dense_dp_size=1,
        moe_tp_size=moe_tp,
        moe_ep_size=moe_ep,
        moe_dp_size=1,
        vision_tp_size=1,
        vision_dp_size=8,
        linear_attn_tp_size=8,
        pp_size=1,
        pp_layer_partition=None,
        nprocs_per_node=8,
        nnodes=1,
        base_gpu_id=0,
        gpu_id_step=1,
    )


def test_muse_spark_open_at_tp8_ep1_has_monokernels() -> None:
    assert model_reasons(_config(), _mapping(8, 1)) == []


@pytest.mark.parametrize("moe_tp, moe_ep", [(1, 8), (4, 2), (2, 4)])
def test_other_moe_splits_keep_the_regular_path(moe_tp, moe_ep) -> None:
    """Only MoE TP8 / EP1 is served: on a TP1 / EP8 server a rank holds whole
    experts, not the slice of every expert that the kernel reads."""
    assert model_reasons(_config(), _mapping(moe_tp, moe_ep)) == [NOT_TP8]


class _UnpackedLayer(torch.nn.Module):
    """What enable_decode_monokernels touches of a monokernel decoder layer:
    its launch."""

    def __init__(self) -> None:
        super().__init__()
        self.fused = None
        self.front = None


def test_a_model_the_kernels_cannot_pack_fails_startup() -> None:
    """--decode-monokernel never serves a layer without its kernel: on a
    split the kernels do not serve, loading fails and names every layer
    with the reason (docs/design/monokernel.md)."""
    model = torch.nn.Module()
    model.config = _config()
    model.mapping = _mapping(4, 2)
    model.layers = torch.nn.ModuleList(_UnpackedLayer() for _ in range(4))
    with pytest.raises(ValueError, match=re.escape(f"{NOT_TP8}: layers 0, 1, 2, 3")):
        enable_decode_monokernels(model)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_cdna4,
    reason="the stuck-poll record is a gfx950 kernel's",
)
@pytest.mark.parametrize(
    "taps, stored",
    [([], 0), ([2, 31, 58], 3), ([1, 31], 0)],
    ids=["no-draft", "launches-store-taps", "a-tap-after-layer-0"],
)
def test_the_state_allocates_what_it_reserved_on_the_iris_heap(
    monkeypatch, taps, stored
) -> None:
    """The model reserves its state's scratch before the Iris heap exists,
    and the heap is created with only those bytes on top of the communication
    buffers. Creating the heap allocates the scratch before any communication
    buffer, and the state takes that buffer and allocates nothing more, with
    and without the draft's taps. The taps are each rank's own (no peer writes
    or reads them), so they stay off the heap."""
    from tokenspeed_kernel.ops.communication import _iris
    from tokenspeed_kernel.ops.model.muse_spark.monokernel import FusedDecodeLayer

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(_UnpackedLayer() for _ in range(62))
    # Sliding and full layers' plans differ in size; the largest serves all.
    for index in range(1, 61):
        model.layers[index].fused = FusedDecodeLayer(
            decode=None, weights=None, scratch_pairs=4096 + index, late_weights=None
        )
    for index in (0, 61):
        model.layers[index].front = FusedDecodeLayer(
            decode=None, weights=None, scratch_pairs=5000 + index, late_weights=None
        )
    model.layers_to_capture = taps
    monkeypatch.setattr(_iris, "_reserved", {})
    monkeypatch.setattr(_iris, "_leading", None)
    monkeypatch.setattr(_iris, "_leading_buffer", None)
    monkeypatch.setattr(_iris, "_context", None)
    monkeypatch.setattr(_iris, "_heap_size", None)
    monkeypatch.setattr(_iris, "_spans_hosts", False)
    monkeypatch.setattr(_iris, "_unmapped_reason", None)
    reserve_monokernel_heap(model)
    reserved = _iris._reserved["muse_spark_monokernel"]

    # A heap that records each allocation at the Torch allocator's alignment.
    allocated: list[int] = []

    class Heap:
        heap = SimpleNamespace(allocator=Mock(spec=_iris.TorchAllocator))

        def get_rank(self) -> int:
            return 0

        def get_num_ranks(self) -> int:
            return 1

        def get_heap_bases(self) -> torch.Tensor:
            return torch.tensor([10 << 20])

        def empty(self, shape, dtype) -> torch.Tensor:
            allocated.append(_iris.allocation_bytes(tuple(shape), dtype))
            return torch.empty(shape, dtype=dtype, device="meta")

        def zeros(self, shape, dtype):
            allocated.append(_iris.allocation_bytes(tuple(shape), dtype))
            return torch.zeros(shape, dtype=dtype, device="cuda")

    class Group:
        def __init__(self, ctx, group=None, rank=0, device=None):
            self.bases = torch.zeros(8, dtype=torch.int64)

        def finish_prepare(self) -> None:
            pass

    sizes: list[int] = []

    def create(heap_size, device, **options):
        sizes.append(heap_size)
        return Heap()

    monkeypatch.setattr(_iris.iris, "iris", create)
    monkeypatch.setattr(_iris, "IrisGroup", Group)
    monkeypatch.setitem(global_server_args_dict, "monokernel_stuck_record_dir", None)
    _iris.get_or_create_context(heap_size=300 << 20)
    assert sizes == [(300 << 20) + reserved]
    scratch_bytes = _iris.allocation_bytes((5000 + 61,), torch.int64)
    assert reserved == _iris.LEADING_BOUNDARY + scratch_bytes
    assert allocated == [54 << 20, scratch_bytes]
    fused, fronts = _launches(model)
    state = MuseSparkMonokernelState(fused, fronts, None, None, 0, taps)
    assert state.scratch.numel() == 5000 + 61
    assert len(state.tap_slots) == stored
    assert allocated == [54 << 20, scratch_bytes]
    if stored:
        assert state.taps.shape == (MAX_ROWS, stored, HIDDEN)
        assert state.taps.device.type == "cuda"
    else:
        assert state.taps is None


def test_only_the_last_layers_front_takes_over_from_a_launch() -> None:
    """Layer 60 hands its owned columns and layer 61's projection to layer
    61's front. Layer 0's front hands nothing to layer 1: layer 1 projects
    its own q | k | v, or it would read what layer 60 wrote for layer 61 in
    the step before (both use the same copy)."""
    fused = dict.fromkeys(range(1, 61))
    served = MuseSparkMonokernelState.served_layers(fused, dict.fromkeys((0, 61)))
    assert sorted(served) == list(range(1, 62))
    proj = torch.arange(2)
    for rows in (8, 16):
        assert projection_hand_off(1, rows, served, proj)[0] is None
        assert projection_hand_off(60, rows, served, proj)[1] == proj[1]
        assert projection_hand_off(61, rows, served, proj)[0] == proj[1]
        assert projection_hand_off(0, rows, served, proj)[0] is None
    assert not hands_whole_rows(60, served, frozenset(), False)
    assert hands_whole_rows(60, served, frozenset({61}), False)
    # Without a front for the last layer the regular one takes whole rows.
    served = MuseSparkMonokernelState.served_layers(fused, dict.fromkeys((0,)))
    assert sorted(served) == list(range(1, 61))
    assert hands_whole_rows(60, served, frozenset(), False)


@pytest.mark.parametrize("packed", [(), (0,), (61,), (0, 61)])
def test_the_fronts_launch_together_or_not_at_all(monkeypatch, packed) -> None:
    """Launches one after another use the mailbox copies of even and odd
    layers in turn, over the end of a step too. With one front alone layer
    60 and the next step's layer 0, or layer 61 and the next step's layer 1,
    would use the same copy."""
    from tokenspeed_kernel.ops.model.muse_spark.monokernel import FusedDecodeLayer

    def launch() -> FusedDecodeLayer:
        return FusedDecodeLayer(
            decode=None, weights=None, scratch_pairs=1, late_weights=None
        )

    model = torch.nn.Module()
    model.config, model.mapping = _config(), _mapping(8, 1)
    model.layers = torch.nn.ModuleList(_UnpackedLayer() for _ in range(62))
    boundary = [muse_spark_monokernel.BOUNDARY_LAYER]
    for name, make in {
        "prepare_layer": lambda m, i: boundary if i in (0, 61) else launch(),
        "prepare_front": lambda m, i: launch() if i in packed else None,
        "reserve_monokernel_heap": lambda m: None,
    }.items():
        monkeypatch.setattr(muse_spark_monokernel, name, make)
    enable_decode_monokernels(model)
    fused, fronts = _launches(model)
    order = sorted({**fused, **fronts})
    assert sorted(fronts) == ([0, 61] if packed == (0, 61) else [])
    assert all((a + b) % 2 for a, b in zip(order, order[1:] + order[:1]))


def test_the_launches_alternate_the_copies_over_steps_of_any_width() -> None:
    """The front launches run in steps of one request only. Whatever the next
    step's number of requests, its first launch must not use the mailbox copy
    of the launch before it."""
    assert takes_fronts(8, _ctx(ForwardMode.DECODE, 1, 8))
    assert not takes_fronts(16, _ctx(ForwardMode.DECODE, 2, 16))
    assert not takes_fronts(8, _ctx(ForwardMode.EXTEND, 1, 8))
    fused, fronts = dict.fromkeys(range(1, 61)), dict.fromkeys((0, 61))
    for has_fronts in (True, False):
        state = MuseSparkMonokernelState.__new__(MuseSparkMonokernelState)
        state.has_fronts = has_fronts
        numbers = {}
        for requests in (1, 2):
            launching = {**fused, **(fronts if has_fronts and requests == 1 else {})}
            numbers[requests] = [
                state.launch_number(i, requests) for i in sorted(launching)
            ]
            assert numbers[requests] == list(range(len(launching)))
        for step in (1, 2):
            for after in (1, 2):
                assert (numbers[step][-1] + numbers[after][0]) % 2


def test_a_front_launch_never_leaves_a_handed_over_step_to_the_regular_code() -> None:
    """After layer 60 handed its columns over, the residual rows that layer
    61 gets are old. A front that cannot launch must then fail, not return
    None. It returns None only for forwards in which no layer launches."""
    layer = MuseSparkMonokernelLayer.__new__(MuseSparkMonokernelLayer)
    layer.layer_id, layer.front, layer.monokernel_state = 61, object(), None
    rows = torch.zeros(8, 16)
    decode = _ctx(ForwardMode.DECODE, 1, 8)
    prefill = _ctx(ForwardMode.EXTEND, 1, 8)
    assert layer.decode_front(rows, prefill, None, None) is None
    with pytest.raises(RuntimeError, match="before its launch state"):
        layer.decode_front(rows, decode, None, None)
    layer.monokernel_state = object()
    with pytest.raises(RuntimeError, match="FP8 copy"):
        layer.decode_front(rows, decode, rows, (rows, rows))
    layer.front = None
    assert layer.decode_front(rows, decode, None, None) is None


def test_an_fp8_kv_cache_takes_the_kernels(monkeypatch) -> None:
    """The kernels read and write the regular path's unit-scale FP8 e4m3."""
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", "fp8_e4m3")
    assert model_reasons(_config(), _mapping(8, 1)) == []


def test_an_mxfp8_kv_cache_keeps_the_regular_path(monkeypatch) -> None:
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", "mxfp8")
    assert model_reasons(_config(), _mapping(8, 1)) == [OTHER_KV]


def _attention() -> PagedAttention:
    """One Muse Spark rank's attention: 16 q heads, 2 KV heads of 64."""
    return PagedAttention(16, 64, 0.125, 2, 1, rotary_emb=None, qk_norm=None)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8_e4m3", "auto"])
def test_a_layer_with_fp8_kv_scales_keeps_the_regular_path_on_an_fp8_cache(
    monkeypatch, kv_cache_dtype
) -> None:
    """A checkpoint's k_scale applies to an FP8 cache, and the kernels apply
    none; a BF16 cache ignores the scales."""
    monkeypatch.setitem(global_server_args_dict, "kv_cache_dtype", kv_cache_dtype)
    attention = _attention()
    assert kv_reasons(attention) == []
    attention.load_kv_cache_scale("model.layers.1.self_attn.k_scale", torch.tensor(2.0))
    want = [SCALED_KV] if kv_cache_dtype == "fp8_e4m3" else []
    assert kv_reasons(attention) == want


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"output_multiplier": 0.125}, OTHER_CONSTANTS),
        ({"qk_scale_factor": 4.0}, OTHER_CONSTANTS),
        ({"num_local_experts": 128}, OTHER_SHAPES),
        ({"moe_hidden_size": 2048}, OTHER_SHAPES),
    ],
)
def test_other_baked_in_values_keep_the_regular_path(override, reason) -> None:
    """The kernel bakes Muse Spark Open's dimensions and constants in: a
    checkpoint with other values has no monokernel."""
    assert model_reasons(_config(**override), _mapping(8, 1)) == [reason]


def _fp8_projection(enabled: bool) -> muse_spark._DenseFp8Weight:
    """A QKV projection's FP8 copy (--dense-fp8-small-m qkv). Preparing runs the FP8 GEMM, so on the host a placeholder
    copy stands in for the converted weight: the launches only ask the
    window predicate."""
    fp8 = muse_spark._DenseFp8Weight(
        "qkv_proj",
        enabled,
        muse_spark._DENSE_FP8_QKV_MIN_ROWS,
        muse_spark._DENSE_FP8_MAX_ROWS,
    )
    if enabled:
        fp8.weight = torch.empty(0, dtype=torch.float8_e4m3fn)
        fp8.scale = torch.empty(0)
    return fp8


def test_no_launch_has_rows_that_the_dense_fp8_projections_take() -> None:
    """The launches run every dense projection in BF16, so they must never
    take the rows that the regular layer projects in FP8: every decode or
    verify step that takes the kernels (at most 2 requests of at most 8
    rows) is below the FP8 window, which starts at 33 rows, the start the
    load-time refusal compares against."""
    assert muse_spark.MONOKERNEL_MAX_ROWS < muse_spark._DENSE_FP8_QKV_MIN_ROWS
    fp8 = _fp8_projection(True)
    assert fp8.applies(33) and not fp8.applies(32)
    for bs in range(1, 5):
        for rows in range(bs, 300, bs):
            ctx = _ctx(ForwardMode.DECODE, bs, rows)
            assert not (takes_monokernels(rows, ctx) and fp8.applies(rows)), (bs, rows)


def test_a_launch_refuses_an_fp8_copy_of_its_input_rows() -> None:
    """A launch projects in BF16: an FP8 copy of its input rows handed to it
    fails the step instead of being dropped. The refusal comes before the
    launch reads any packed state."""
    layer = muse_spark.MuseSparkMonokernelDecoderLayer.__new__(
        muse_spark.MuseSparkMonokernelDecoderLayer
    )
    torch.nn.Module.__init__(layer)
    layer.layer_id = 1
    rows = torch.zeros(1, HIDDEN)
    with pytest.raises(RuntimeError, match="layer 1 got an FP8 copy"):
        layer._decode(
            1,
            positions=torch.zeros(1, dtype=torch.int64),
            hidden_states=rows,
            ctx=None,
            attention_input=rows.to(torch.bfloat16),
            attention_input_fp8=(rows.to(torch.float8_e4m3fn), torch.ones(1)),
            next_input_layernorm=None,
            owned_global_rows=None,
        )
