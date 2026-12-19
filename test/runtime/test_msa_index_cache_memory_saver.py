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

"""Packed MSA index pages preserve their bytes across memory release."""

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=60,
    suite="runtime-1gpu",
    exclusive_gpu="checks allocator reclamation through memory release",
)


def _check_release_resume(cache_format):
    from test.runtime.models.test_minimax_m3 import _msa_model_config, _msa_server_args

    from tokenspeed_kernel.numerics.torch.kvcache import torch_quantize_fp4_kv
    from tokenspeed_kernel.ops.attention.msa import msa_store_mxfp4_index
    from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
        _store_index_k_kernel,
    )

    from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig
    from tokenspeed.runtime.layers.attention.kv_cache.factory import (
        create_cache_arena,
        create_cache_pool,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
        prepare_cache_setup,
    )

    model = _msa_model_config()
    args = _msa_server_args(
        attention_backend="triton",
        msa_index_cache_dtype=cache_format,
        kv_cache_dtype="bfloat16",
        kv_offload_config=None,
        max_total_tokens=256,
        enable_prefix_caching=True,
    )
    config = MSAConfig.generate(args, model)
    setup = prepare_cache_setup(
        family="msa",
        server_args=args,
        model_config=model,
        attn_config=config,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=4 * 1024**2,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )
    arena = create_cache_arena(
        setup.spec, device="cuda", enable_memory_saver=True, backup_device_kv=True
    )
    pool = create_cache_pool(
        setup.spec, config, arena, num_layers=model.num_attention_layers, rank=0
    )
    cache = pool.get_index_k_buffer(min(config.component(MSAConfig).sparse_layer_ids))
    saver = arena.memory_saver_adapter
    with saver.named_region("executor_inputs"):
        keys = torch.randn(65, 128, device="cuda", dtype=torch.bfloat16)
        slots = torch.arange(65, device="cuda", dtype=torch.int64) + 128
    address = cache.data_ptr()
    for rows in (1, 17, 65):
        keys.normal_()
        if cache_format == "mxfp4":
            msa_store_mxfp4_index(keys[:rows], cache, slots[:rows])
        else:
            _store_index_k_kernel[(rows,)](
                keys,
                cache,
                slots,
                keys.stride(0),
                keys.stride(1),
                cache.stride(0),
                cache.stride(1),
                head_dim=128,
                BLOCK_D=128,
                ENABLE_PDL=False,
                FP4=True,
                num_warps=4,
            )
            packed, scales = torch_quantize_fp4_kv(keys[:rows].cpu())
            expected = torch.cat((packed, scales), dim=-1)
            torch.testing.assert_close(
                cache[128 : 128 + rows].cpu(), expected, rtol=0, atol=0
            )
        snapshot = cache.cpu()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume()
        assert cache.data_ptr() == address
        torch.testing.assert_close(cache.cpu(), snapshot, rtol=0, atol=0)


@pytest.mark.parametrize("cache_format", ["nvfp4", "mxfp4"])
def test_msa_index_cache_release_resume(cache_format):
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU and memory-saver hooks")
    if cache_format == "mxfp4":
        from tokenspeed_kernel.platform import current_platform

        if not current_platform().is_amd or not torch.cuda.get_device_properties(
            0
        ).gcnArchName.startswith("gfx950"):
            pytest.skip("MXFP4 MSA index storage currently requires gfx950")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                f"from test.runtime.test_msa_index_cache_memory_saver import _check_release_resume; _check_release_resume({cache_format!r})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
