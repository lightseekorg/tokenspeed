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

"""Stacked context projection preserves the per-layer cache and weight lifecycle."""

import contextlib
import gc
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import register_workspace_region
from transformers import PretrainedConfig

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.model_runner import ModelRunner
from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models.dflash import DFlashDraftModel
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from test.runtime.cache_pool_test_utils import (  # noqa: E402
    make_mha_memory_plan,
    make_pool,
)
from test.runtime.test_dflash_bitwise_draft import row_ordered_mm  # noqa: E402


@contextlib.contextmanager
def environment():
    registry = KernelRegistry.get()
    snapshot = registry.snapshot()
    saved = dict(global_server_args_dict)
    registry.register(
        KernelSpec(
            name="test_stacked_context_mm",
            family="gemm",
            mode="mm",
            solution="test_stacked_context",
            format_signatures=format_signatures(
                ("a", "b"), "dense", {torch.bfloat16, torch.float16}
            ),
            features=frozenset({"batch_invariant"}),
            priority=10000,
        ),
        row_ordered_mm,
    )
    global_server_args_dict.update(
        numerics="rl-bitwise", enable_draft_forward_batch_invariant=True
    )
    try:
        yield
    finally:
        registry.restore(snapshot)
        global_server_args_dict.clear()
        global_server_args_dict.update(saved)


def build(bias, dtype, cache_dtype, pool_type):
    config = PretrainedConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        intermediate_size=256,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=256,
        attention_bias=bias,
        layer_types=["sliding_attention"] * 2,
        sliding_window=128,
        dflash_config={"target_layer_ids": [1, 2], "block_size": 8},
    )
    with set_default_torch_dtype(dtype), torch.device("cuda"):
        model = DFlashDraftModel(config, Mapping(rank=0, world_size=1))
    for param in model.parameters():
        param.data.normal_(std=0.02)
    plan = make_mha_memory_plan(
        size=256,
        prefix_granularity=64,
        layer_num=2,
        kv_heads=1,
        head_dim=128,
        dtype=cache_dtype,
    )
    _, pool = make_pool(
        pool_type,
        plan,
        device="cuda",
        dtype=cache_dtype,
        head_num=1,
        head_dim=128,
        layer_num=2,
        rank=0,
    )
    x = torch.randn(8, 128, device="cuda", dtype=dtype)
    positions = torch.arange(8, device="cuda", dtype=torch.int64) + 5
    slots = torch.arange(8, device="cuda", dtype=torch.int64) + 1
    return model, pool, x, positions, slots


def reference(model, pool, x, positions, slots):
    for layer in model.layers:
        attn = layer.self_attn
        k, v = attn.kv_proj_only(x)
        k = attn.apply_k_rope(positions, attn.apply_k_norm(k))
        pool.set_kv_buffer(attn.attn, slots, k.view(-1, 1, 128), v.view(-1, 1, 128))


def contents(pool):
    return [plane.clone() for layer in range(2) for plane in pool.get_kv_buffer(layer)]


class ScatterOnlyPool(MHATokenToKVPool):
    kv_write_target = CachePool.kv_write_target


def test_context_write_preserves_scatter_only_pools():
    with environment():
        model, pool, x, positions, slots = build(
            False, torch.bfloat16, torch.bfloat16, ScatterOnlyPool
        )
        reference(model, pool, x, positions, slots)
        expected = contents(pool)
        for layer in range(2):
            for plane in pool.get_kv_buffer(layer):
                plane.zero_()
        assert model._prepare_context_kv_projection()
        model.write_context_kv(x, positions, slots, pool, attn_backend=None)
        for actual, wanted in zip(contents(pool), expected, strict=True):
            assert torch.equal(
                actual[slots].view(torch.uint8), wanted[slots].view(torch.uint8)
            )


def test_context_projection_rejects_mixed_weight_dtypes():
    with environment():
        model, _, _, _, _ = build(
            False, torch.bfloat16, torch.bfloat16, MHATokenToKVPool
        )
        model.layers[1].self_attn.qkv_proj.to(dtype=torch.float16)
        assert not model._prepare_context_kv_projection()
        assert model.context_kv_plan is None
        assert model.context_kv_weight is None


def test_context_projection_allocation_failure_keeps_layerwise_path(monkeypatch):
    from tokenspeed.runtime.models import dflash

    @contextlib.contextmanager
    def exhausted_workspace():
        raise torch.OutOfMemoryError("simulated workspace allocation failure")
        yield

    with environment():
        model, pool, x, positions, slots = build(
            True, torch.bfloat16, torch.bfloat16, MHATokenToKVPool
        )
        with monkeypatch.context() as patch:
            patch.setattr(dflash, "persistent_workspace_region", exhausted_workspace)
            with pytest.raises(torch.OutOfMemoryError):
                model._prepare_context_kv_projection()
        assert model.context_kv_plan is None
        assert model.context_kv_weight is None
        assert model.context_kv_bias is None
        model.write_context_kv(x, positions, slots, pool, attn_backend=None)
        expected = contents(pool)
        assert model._prepare_context_kv_projection()
        model.write_context_kv(x, positions, slots, pool, attn_backend=None)
        for actual, wanted in zip(contents(pool), expected, strict=True):
            assert torch.equal(
                actual[slots].view(torch.uint8), wanted[slots].view(torch.uint8)
            )


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize(
    "dtype,cache_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float16, torch.bfloat16),
    ],
)
def test_context_projection_and_refresh_preserve_cache_bits(bias, dtype, cache_dtype):
    with environment():
        model, pool, x, positions, slots = build(
            bias, dtype, cache_dtype, MHATokenToKVPool
        )
        for layer in range(2):
            for plane in pool.get_kv_buffer(layer):
                plane.zero_()
        reference(model, pool, x, positions, slots)
        expected = contents(pool)
        assert model._prepare_context_kv_projection()
        address = model.context_kv_weight.data_ptr()
        allocated = torch.cuda.memory_allocated()
        assert model._prepare_context_kv_projection()
        assert model.context_kv_weight.data_ptr() == address
        assert torch.cuda.memory_allocated() == allocated
        model.write_context_kv(x, positions, slots, pool, attn_backend=None)
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(contents(pool), expected, strict=True)
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            model.write_context_kv(x, positions, slots, pool, attn_backend=None)
        for iteration in range(3):
            x.normal_()
            positions.add_(1)
            model.load_weights(
                [
                    (
                        "layers.0.self_attn.k_proj.weight",
                        torch.randn(128, 128, device="cuda", dtype=dtype) * 0.02,
                    )
                ]
            )
            if bias:
                model.load_weights(
                    [
                        (
                            "layers.1.self_attn.v_proj.bias",
                            torch.randn(128, device="cuda", dtype=dtype) * 0.02,
                        )
                    ]
                )
            assert model.context_kv_weight.data_ptr() == address
            reference(model, pool, x, positions, slots)
            expected = contents(pool)
            graph.replay()
            assert all(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                for a, b in zip(contents(pool), expected, strict=True)
            ), iteration


def test_context_rope_write_changes_rows_without_recompiling():
    from test.runtime.test_dflash_context_projection import _kernel_test_utils

    from tokenspeed_kernel.ops.attention.prologue.triton import _gqa_prologue_kernel

    with environment():
        model, pool, _, _, _ = build(
            False, torch.bfloat16, torch.bfloat16, MHATokenToKVPool
        )
        model._prepare_context_kv_projection()
        x = torch.randn(48, 128, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(48, device="cuda", dtype=torch.int64)
        slots = positions + 1
        for rows in (1, 16, 17):
            model.write_context_kv(
                x[:rows], positions[:rows], slots[:rows], pool, attn_backend=None
            )
        with _kernel_test_utils().assert_no_triton_compile(_gqa_prologue_kernel):
            for rows in (3, 7, 19, 32, 33, 48):
                reference(model, pool, x[:rows], positions[:rows], slots[:rows])
                expected = contents(pool)
                model.write_context_kv(
                    x[:rows], positions[:rows], slots[:rows], pool, attn_backend=None
                )
                assert all(
                    torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    for a, b in zip(contents(pool), expected, strict=True)
                )


def memory_check():
    with environment():
        saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
        register_workspace_region(None)
        with saver.named_region("workspace"):
            model, pool, x, positions, slots = build(
                True, torch.bfloat16, torch.bfloat16, MHATokenToKVPool
            )
            for layer in range(2):
                for plane in pool.get_kv_buffer(layer):
                    plane.zero_()
        # Exercise the pre-KV runner entry before the executor registers its scope.
        # Checkpoint loading is outside this allocator-lifecycle test.
        runner = ModelRunner.__new__(ModelRunner)
        runner.model = model
        runner.memory_saver_adapter = saver
        runner.expert_placement = None
        runner.model_config = ModelConfig.__new__(ModelConfig)
        runner.model_config.dtype = torch.bfloat16
        assert runner.prepare_communication_runtime(x.shape[0])
        assert model.context_kv_weight is not None
        assert model.context_kv_bias is not None
        register_workspace_region(partial(saver.named_region, "workspace"))
        with saver.named_region("workspace"):
            model.write_context_kv(x, positions, slots, pool, attn_backend=None)
        expected = [p.cpu() for layer in range(2) for p in pool.get_kv_buffer(layer)]
        weight = model.context_kv_weight.cpu()
        bias = model.context_kv_bias.cpu()
        address = model.context_kv_weight.data_ptr()
        bias_address = model.context_kv_bias.data_ptr()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            model.write_context_kv(x, positions, slots, pool, attn_backend=None)
        torch.cuda.current_stream().wait_stream(stream)
        for _ in range(3):
            gc.collect()
            torch.cuda.empty_cache()
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            ordinary = sum(
                s["total_size"]
                for s in torch.cuda.memory_snapshot()
                if s["device"] == torch.cuda.current_device()
                and tuple(s["segment_pool_id"]) == (0, 0)
            )
            assert ordinary == 0, ordinary
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            assert model.context_kv_weight.data_ptr() == address
            assert model.context_kv_bias.data_ptr() == bias_address
            assert torch.equal(model.context_kv_weight.cpu(), weight)
            assert torch.equal(model.context_kv_bias.cpu(), bias)
            graph.replay()
            torch.cuda.synchronize()
            actual = [p.cpu() for layer in range(2) for p in pool.get_kv_buffer(layer)]
            assert all(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                for a, b in zip(actual, expected, strict=True)
            )
        register_workspace_region(None)


def test_context_projection_survives_three_memory_releases():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA VMM memory saver hooks")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "memory"],
            check=True,
            timeout=180,
        )


if __name__ == "__main__":
    assert sys.argv[1:] == ["memory"]
    memory_check()
