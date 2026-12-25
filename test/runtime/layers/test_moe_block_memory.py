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

"""Persistent storage of the fused A4W4 MoE block stays out of ordinary segments.

The gfx950 A4W4 block fuses its router and shared expert: the shared expert's
scale banks are made while weights are post-processed, and the router's
arrival counters come from ``zeroed_state``. A memory release unmaps only the
memory saver's regions, so none of this may sit in an ordinary Torch
allocator segment (``segment_pool_id == (0, 0)``). ``torch_memory_saver`` has
no ROCm build, so the check stands two private memory pools in for its
``weights`` region and its CPU-backed ``workspace`` region and asserts the
placement the release relies on, over repeated eager and graph runs.

The block's deferred-combine entry, whose deferred routes the next fused
all-reduce + RMSNorm finalizes, is checked against its ordinary output here
too, as it feeds a single-rank communication manager. So is the shared
expert the routed launch takes: the block holds its weights once, as many
bytes as the block that runs it separately.
"""

import gc
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

_HIDDEN = 1024
_INTERMEDIATE = 256
_EXPERTS = 128
_TOP_K = 8

# The Quark export of a dynamic-MXFP4 (W4A4) checkpoint such as GLM-5.3's.
_E8M0_FP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "ch_axis": -1,
    "group_size": 32,
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
}
_QUARK_DYNAMIC_MXFP4 = {
    "quant_method": "quark",
    "global_quant_config": {
        "input_tensors": {**_E8M0_FP4, "is_dynamic": True},
        "weight": {**_E8M0_FP4, "is_dynamic": False},
    },
    "export": {"pack_method": "reorder", "weight_format": "real_quantized"},
}


def _ordinary_bytes() -> int:
    """Bytes held by ordinary Torch allocator segments on this device."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _pools(tensors) -> set[tuple[int, int]]:
    """Allocator pool ids of the segments holding ``tensors``."""
    pointers = [t.data_ptr() for t in tensors]
    pools = set()
    for segment in torch.cuda.memory_snapshot():
        first = segment["address"]
        if any(first <= p < first + segment["total_size"] for p in pointers):
            pools.add(tuple(segment["segment_pool_id"]))
    return pools


def _fused_a4w4_block(fusions):
    """A GLM-5-like MXFP4 (W4A4) block whose routed launch runs the shared
    expert, loaded with random weights and post-processed by the loader."""
    from torch import nn

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.activation import SiluAndMul
    from tokenspeed.runtime.layers.mlp import GatedMLP
    from tokenspeed.runtime.layers.moe.block import MoEBlock
    from tokenspeed.runtime.layers.moe.expert import MoELayer
    from tokenspeed.runtime.layers.moe.topk import TopK
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.model_loader.loader import run_post_load_hooks
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype

    quant = Mxfp4Config.from_config(_QUARK_DYNAMIC_MXFP4)
    generator = torch.Generator(device="cuda").manual_seed(0)
    dense = Mapping(rank=0, world_size=1).dense
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        gate = nn.Linear(_HIDDEN, _EXPERTS, bias=False)
        experts = MoELayer(
            top_k=_TOP_K,
            num_experts=_EXPERTS,
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            quant_config=quant,
            layer_index=0,
            prefix="model.layers.0.mlp",
        )
        shared = GatedMLP.tensor_parallel(
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            activation=SiluAndMul(),
            tp_rank=dense.tp_rank,
            tp_size=dense.tp_size,
            tp_group=dense.tp_group,
            reduce_results=False,
            fusions=(),
            quant_config=quant,
            prefix="model.layers.0.mlp.shared_experts",
        )
    gate.weight.data.copy_(
        torch.randn(_EXPERTS, _HIDDEN, device="cuda", generator=generator).bfloat16()
        * 0.02
    )
    codes = (
        experts.w13_weight,
        experts.w2_weight,
        shared.gate_up_proj.weight,
        shared.down_proj.weight,
    )
    scales = (
        experts.w13_weight_scale,
        experts.w2_weight_scale,
        shared.gate_up_proj.weight_scale,
        shared.down_proj.weight_scale,
    )
    for param in codes:
        param.data.copy_(
            torch.randint(0, 256, param.shape, device="cuda", generator=generator).to(
                torch.uint8
            )
        )
    for param in scales:
        param.data.copy_(
            torch.randint(118, 124, param.shape, device="cuda", generator=generator).to(
                torch.uint8
            )
        )
    bias = torch.randn(_EXPERTS, device="cuda", generator=generator) * 0.01
    topk = TopK(
        top_k=_TOP_K,
        renormalize=True,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        correction_bias=bias,
        routed_scaling_factor=2.5,
        output_format=experts.topk_output_format,
        router_bias_space="score",
    )
    block = MoEBlock(gate, topk, experts, shared, None, fusions)
    run_post_load_hooks(block, torch.device("cuda"))
    return block


def _check_fused_block_placement() -> None:
    import tokenspeed_kernel.workspace as workspace
    from tokenspeed_kernel.workspace import capture_session

    from tokenspeed.runtime.layers.moe.block import MoEBlockFusion

    weights_pool = torch.cuda.MemPool()
    workspace_pool = torch.cuda.MemPool()
    inputs_pool = torch.cuda.MemPool()
    # What the executor registers: its CPU-backed workspace region.
    workspace.set_zeroed_state_region(lambda: torch.cuda.use_mem_pool(workspace_pool))
    generator = torch.Generator(device="cuda").manual_seed(1)

    # The weights region: construction, loading and post-processing.
    with torch.cuda.use_mem_pool(weights_pool):
        block = _fused_a4w4_block(
            (
                MoEBlockFusion.ROUTER_TOPK,
                MoEBlockFusion.SHARED_EXPERT_IN_ROUTED,
                MoEBlockFusion.COMBINE_IN_ALLREDUCE,
            )
        )
    assert block.shared_expert_fused and block.router_topk_fused
    state = block.experts._moe_backend_state
    state_tensors = (state.w13, state.w13_scale, state.w2, state.w2_scale)
    assert _pools(state_tensors) == {weights_pool.id}
    addresses = [t.data_ptr() for t in state_tensors]

    # Executor inputs live in their own persistent region.
    with torch.cuda.use_mem_pool(inputs_pool):
        rows = (1, 4, 32)
        inputs = {
            m: torch.randn(m, _HIDDEN, device="cuda", generator=generator).bfloat16()
            for m in rows
        }
        static = torch.zeros(4, _HIDDEN, device="cuda", dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        graph.register_generator_state(
            torch.cuda.default_generators[torch.cuda.current_device()]
        )

    @torch.no_grad()
    def eager() -> dict[int, torch.Tensor]:
        # Up to 32 rows the router is fused too, so no BLAS workspace appears.
        outputs = {m: block(x, m, m).cpu() for m, x in inputs.items()}
        # The deferred-combine entry allocates nothing persistent either.
        for m, x in inputs.items():
            deferred = block.forward_deferred_combine(x, m, m).finalize()
            torch.testing.assert_close(deferred.cpu(), outputs[m], rtol=0, atol=0)
        return outputs

    expected = eager()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream):
        block(static, 4, 4)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            captured = block(static, 4, 4)
    torch.cuda.current_stream().wait_stream(stream)
    static.copy_(inputs[4])
    graph.replay()
    torch.testing.assert_close(captured.cpu(), expected[4], rtol=0, atol=0)

    for _ in range(3):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        # What a release would leave mapped: nothing outside the regions.
        assert _ordinary_bytes() == 0, _ordinary_bytes()
        assert [t.data_ptr() for t in state_tensors] == addresses
        actual = eager()
        for m in rows:
            torch.testing.assert_close(actual[m], expected[m], rtol=0, atol=0)
        static.copy_(inputs[4])
        graph.replay()
        torch.testing.assert_close(captured.cpu(), expected[4], rtol=0, atol=0)


@torch.no_grad()
def test_deferred_combine_feeds_the_next_norm_bitwise() -> None:
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or not current_platform().is_cdna4:
        pytest.skip("the A4W4 route outputs come from the gfx950 MoE")
    from tokenspeed.runtime.distributed.comm_manager import CommManager
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine
    from tokenspeed.runtime.layers.layernorm import RMSNorm
    from tokenspeed.runtime.layers.moe.block import MoEBlockFusion

    fused = (MoEBlockFusion.ROUTER_TOPK, MoEBlockFusion.SHARED_EXPERT_IN_ROUTED)
    block = _fused_a4w4_block((*fused, MoEBlockFusion.COMBINE_IN_ALLREDUCE))
    assert block.defers_combine(4) and not block.defers_combine(0)
    # Without the fusion, or with the shared expert outside the routed
    # launch, the block keeps its combine.
    assert not _fused_a4w4_block(fused).defers_combine(4)
    assert not _fused_a4w4_block((MoEBlockFusion.COMBINE_IN_ALLREDUCE,)).defers_combine(
        4
    )

    norm = RMSNorm(_HIDDEN).cuda()
    norm.weight.data.copy_(torch.linspace(0.5, 1.5, _HIDDEN, device="cuda"))
    # One rank: no all-reduce to fold the finalize into, so the manager
    # finalizes first and the add + norm follow as for a combined output.
    manager = CommManager(
        mapping=Mapping(rank=0, world_size=1),
        layer_id=1,
        is_moe=True,
        prev_is_moe=True,
        dense_batch_invariant=False,
        input_layernorm=norm,
        post_attn_layernorm=norm,
        query_sharded=False,
    )
    generator = torch.Generator(device="cuda").manual_seed(2)
    # A partial token tile, a full one, and the fused router's largest batch.
    for m in (1, 4, 32):
        x = torch.randn(m, _HIDDEN, device="cuda", generator=generator).bfloat16()
        residual = torch.randn(
            m, _HIDDEN, device="cuda", generator=generator
        ).bfloat16()
        deferred = block.forward_deferred_combine(x, m, m)
        assert isinstance(deferred, DeferredMoECombine) and deferred.num_tokens == m
        # The shared expert's rows come from the routed launch.
        assert deferred.shared_outputs is not None
        combined = block(x, m, m)
        torch.testing.assert_close(deferred.finalize(), combined, rtol=0, atol=0)
        got = manager.input_reduce_norm(deferred, residual.clone(), ctx=None)
        want = manager.input_reduce_norm(combined, residual.clone(), ctx=None)
        for a, b in zip(got, want, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def _loaded_block_bytes(fusions):
    """``_fused_a4w4_block(fusions)`` and the device bytes it holds once the
    loader post-processed it.

    Counts the bytes its tensors requested: an allocator block can be larger
    than its tensor when the cache had no closer fit.
    """

    def requested_bytes() -> int:
        return torch.cuda.memory_stats()["requested_bytes.all.current"]

    gc.collect()
    torch.cuda.synchronize()
    before = requested_bytes()
    block = _fused_a4w4_block(fusions)
    # A shared expert the block dropped is freed with its reference cycles.
    gc.collect()
    torch.cuda.synchronize()
    return block, requested_bytes() - before


@torch.no_grad()
def test_fused_shared_expert_weights_are_held_once() -> None:
    """The routed launch that takes the shared expert holds its weights and
    scales once: the loaded block holds as many bytes as the block that runs
    the shared expert separately, not a second, prepared copy as well, and
    computes that block's output."""
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or not current_platform().is_cdna4:
        pytest.skip("the A4W4 routed launch runs the shared expert on gfx950")
    from tokenspeed.runtime.layers.moe.block import MoEBlockFusion

    fused_in_routed = (MoEBlockFusion.SHARED_EXPERT_IN_ROUTED,)
    # The first block also builds process-wide state, such as kernel caches.
    _loaded_block_bytes(fused_in_routed)
    separate, separate_bytes = _loaded_block_bytes(())
    fused, fused_bytes = _loaded_block_bytes(fused_in_routed)
    assert fused.shared_expert_fused and not separate.shared_expert_fused
    assert fused_bytes == separate_bytes, (fused_bytes, separate_bytes)

    generator = torch.Generator(device="cuda").manual_seed(3)
    # Decode and block stages of the routed launch.
    for m in (1, 4, 77):
        x = torch.randn(m, _HIDDEN, device="cuda", generator=generator).bfloat16()
        expected = separate(x, m, m)
        actual = fused(x, m, m)
        # Only the separate shared expert's BF16 rounding of its SwiGLU
        # differs.
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=2e-2)
        assert (actual == expected).float().mean().item() > 0.99, m


def test_fused_a4w4_block_keeps_no_ordinary_segments() -> None:
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or not current_platform().is_cdna4:
        pytest.skip("the fused A4W4 router and shared expert run on gfx950")
    # A fresh process, so no earlier test's allocations are counted.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from test.runtime.layers.test_moe_block_memory import "
            "_check_fused_block_placement; _check_fused_block_placement()",
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        timeout=600,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
