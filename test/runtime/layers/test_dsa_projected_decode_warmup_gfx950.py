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

"""Check projected DSA startup through the paged serving backend."""

import importlib.util
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.platform import current_platform


def _load_helper(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_cdna4,
    reason="gfx950 projected DSA",
)
@pytest.mark.parametrize("topk", (2048, 2051))
@pytest.mark.parametrize("fp8_groups", (False, True))
def test_dsa_startup_warms_fused_projection_from_a_separate_batch(topk, fp8_groups):
    root = Path(__file__).resolve().parents[3]
    kernel_test = _load_helper(
        "kernel_test_utils", root / "tokenspeed-kernel/test/utils.py"
    )
    cache_test = _load_helper(
        "cache_pool_test_utils", root / "test/runtime/cache_pool_test_utils.py"
    )

    from tokenspeed_kernel.ops.attention.mla import mla_project_value
    from tokenspeed_kernel.ops.quantization.triton import (
        _fp8_token_group_quantize_kernel,
    )
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import attention

    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig
    from tokenspeed.runtime.layers.attention.dcp.comm import ValueProjection
    from tokenspeed.runtime.layers.attention.kv_cache.mla import MLATokenToKVPool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    max_rows, heads, value, capacity = 512, 8, 256, 4096
    dtype = torch.bfloat16
    spec = DSAConfig(
        backend_name="dsa",
        num_attention_heads=heads,
        num_kv_heads=1,
        head_dim=576,
        attn_tp_size=1,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=value,
        kv_cache_dim=576,
        scaling=256**-0.5,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        index_k_format="bf16",
        indexer_logits_dtype=torch.float32,
    )
    config = AttnConfig(
        device="cuda",
        dtype=dtype,
        kv_cache_dtype=dtype,
        kv_cache_quant_method="none",
        context_len=capacity,
        max_bs=max_rows,
        max_resident_requests=max_rows,
        components=(spec,),
    )
    backend = DSABackend(config, spec, kernel_page_size=64)
    backend.init_cuda_graph_state(max_rows)
    layer = PagedAttention(
        heads, 576, spec.scaling, 1, 0, v_head_dim=512, rotary_emb=None, qk_norm=None
    )
    plan = cache_test.make_mla_memory_plan(
        size=capacity, prefix_granularity=64, layer_num=1, latent_width=576, dtype=dtype
    )
    _, pool = cache_test.make_pool(
        MLATokenToKVPool,
        plan,
        device="cuda",
        model_dtype=dtype,
        dtype=dtype,
        quant_method="none",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        layer_num=1,
        rank=0,
    )
    generator = torch.Generator(device="cuda").manual_seed(65)
    pool.get_key_buffer(0).normal_(generator=generator)
    q = torch.randn(
        (max_rows, heads, 576), device="cuda", dtype=dtype, generator=generator
    )
    weight = torch.randn(
        (heads, value, 512), device="cuda", dtype=dtype, generator=generator
    ).transpose(1, 2)
    slots = (
        torch.arange(topk, device="cuda", dtype=torch.int32)
        .expand(max_rows, -1)
        .contiguous()
    )
    lengths = torch.full((max_rows,), 33, device="cuda", dtype=torch.int32)
    page_table = torch.zeros(
        (max_rows, backend.max_num_pages), device="cuda", dtype=torch.int32
    )
    backend.refresh_decode_metadata(max_rows, max_rows, lengths, page_table)
    gate = torch.zeros((max_rows, heads * value), device="cuda", dtype=dtype)
    out = torch.empty_like(gate)
    codes = torch.empty_like(out, dtype=torch.float8_e4m3fn)
    scales = torch.empty(
        (max_rows, heads * value // 128), device="cuda", dtype=torch.float32
    )

    def selects_projection(rows):
        return backend.projects_decode_values(
            layer,
            tokens=rows,
            topk=topk,
            q_len_per_req=1,
            value_head_dim=value,
            gated=True,
        )

    assert not selects_projection(max_rows)
    assert selects_projection(64)

    def run(rows, *, warm):
        with kernel_warmup(enabled=warm):
            projection = (
                ValueProjection(
                    weight,
                    gate[:rows],
                    out[:rows],
                    None,
                    codes[:rows] if fp8_groups else None,
                    scales[:rows] if fp8_groups else None,
                )
                if selects_projection(rows)
                else None
            )
            result = backend.forward_sparse_decode(
                q=q[:rows],
                layer=layer,
                token_to_kv_pool=pool,
                bs=rows,
                topk_indices=slots[:rows],
                topk_lens=lengths[:rows],
                value_projection=projection,
            )
            if projection is None:
                result = mla_project_value(
                    result.view(rows, heads, 512),
                    weight,
                    gate=gate[:rows],
                    out=out[:rows],
                )
            return result

    kernels = (
        attention._dsa_dense_mfma_kv_kernel,
        attention._dsa_dense_mfma_reduce_kernel,
        attention._dsa_dense_mfma_reduce_project_kernel,
    )
    if fp8_groups:
        kernels += (_fp8_token_group_quantize_kernel,)
    kernel_test.assert_warmup_covers(
        kernels,
        warm=lambda: run(max_rows, warm=True),
        run=lambda rows: run(rows, warm=False),
        sweep=range(1, max_rows + 1),
    )
    assert torch.isfinite(out).all()
