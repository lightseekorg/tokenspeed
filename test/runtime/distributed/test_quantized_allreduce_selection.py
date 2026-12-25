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

"""``--allreduce-quantization``: which fused all-reduce + RMSNorm launches
reduce quantized payloads, and the options that admit it. The launches
themselves run in test_quantized_allreduce_runtime.py."""

import pytest
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.comm_ops import quantized_allreduce_selected
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs

MAX_FUSED = 2048


def _manager(monkeypatch, quantization: str, **switches) -> CommManager:
    settings = dict(
        enable_allreduce_fusion=True,
        comm_fusion_max_num_tokens=MAX_FUSED,
        allreduce_quantization=quantization,
        layer_boundary_norm="fused",
        moe_combine_order="rank",
    )
    settings.update(switches)
    for key, value in settings.items():
        monkeypatch.setitem(global_server_args_dict, key, value)
    return CommManager(
        mapping=Mapping(rank=0, world_size=4, attn_tp_size=4, dense_tp_size=4),
        layer_id=1,
        is_moe=False,
        prev_is_moe=False,
        dense_batch_invariant=False,
        query_sharded=False,
    )


def test_off_keeps_large_rows_unfused(monkeypatch):
    manager = _manager(monkeypatch, "none")
    assert manager.should_fuse(MAX_FUSED, ctx=None)
    for rows in (MAX_FUSED + 1, 8192):
        assert not quantized_allreduce_selected(rows)
        assert not manager.should_fuse(rows, ctx=None)


@pytest.mark.parametrize("quantization", ["int8", "fp8"])
def test_only_rows_past_the_exact_kernels_are_quantized(monkeypatch, quantization):
    manager = _manager(monkeypatch, quantization)
    for rows in (1, 64, MAX_FUSED):
        # The exact fused kernels keep their rows.
        assert not quantized_allreduce_selected(rows)
        assert manager.should_fuse(rows, ctx=None)
    for rows in (MAX_FUSED + 1, 8192):
        assert quantized_allreduce_selected(rows)
        assert manager.should_fuse(rows, ctx=None)
    assert not manager.should_fuse(0, ctx=None)


@pytest.mark.parametrize(
    "switch",
    [
        {"enable_allreduce_fusion": False},
        {"layer_boundary_norm": "unfused"},
        {"moe_combine_order": "slot"},
    ],
)
def test_vetoes_of_the_fusion_apply_to_quantized_rows(monkeypatch, switch):
    manager = _manager(monkeypatch, "int8", **switch)
    assert not manager.should_fuse(8192, ctx=None)


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the option is accepted on gfx950"
)
def test_server_args_need_the_fusion():
    tp4 = dict(model="x", world_size=4, attn_tp_size=4)
    args = ServerArgs(**tp4, allreduce_quantization="int8")
    assert args.enable_allreduce_fusion
    assert args.allreduce_quantization == "int8"
    assert ServerArgs(**tp4).allreduce_quantization == "none"
    # A switch that vetoes the fused all-reduce leaves nothing to quantize.
    with pytest.raises(ValueError, match="allreduce-quantization"):
        ServerArgs(**tp4, allreduce_quantization="fp8", layer_boundary_norm="unfused")
    with pytest.raises(ValueError, match="allreduce-quantization"):
        ServerArgs(**tp4, allreduce_quantization="int4")


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the option is accepted on gfx950"
)
@pytest.mark.parametrize("algorithm", ["EAGLE3", "EAGLE4"])
def test_server_args_refuse_eagle_drafts(algorithm):
    # The EAGLE draft layer's fused norm asks for block-FP8 rows, which the
    # quantized kernel does not write: refused at startup, not on the first
    # large prefill chunk.
    with pytest.raises(ValueError, match="block-FP8"):
        ServerArgs(
            model="x",
            world_size=4,
            attn_tp_size=4,
            allreduce_quantization="int8",
            speculative_algorithm=algorithm,
            speculative_draft_model_path="y",
        )


@pytest.mark.skipif(current_platform().is_cdna4, reason="checks the refusal off gfx950")
def test_server_args_refuse_other_platforms():
    with pytest.raises(ValueError, match="gfx950"):
        ServerArgs(
            model="x", world_size=4, attn_tp_size=4, allreduce_quantization="int8"
        )
