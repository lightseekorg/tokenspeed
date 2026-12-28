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

"""Lazy draft and attention buffers retain their bytes through VMM release."""

import gc
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=60,
    suite="runtime-1gpu",
    exclusive_gpu="checks allocator reclamation through CUDA VMM release",
)


@torch.inference_mode()
def _check_lazy_buffers():
    from tokenspeed_kernel.workspace import register_workspace_region
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
    from tokenspeed.runtime.layers.attention.backends.state.mamba import (
        MambaAttnBackend,
    )
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig
    from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.dflash import DFlashDraftModel
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict.update(
        numerics="auto", enable_memory_saver=True, dsa_slot_order="selection"
    )
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    dsa_spec = DSAConfig(
        num_attention_heads=64,
        num_kv_heads=1,
        head_dim=576,
        attn_tp_size=1,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kv_cache_dim=576,
        scaling=192**-0.5,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        index_k_format="fp8_scaled",
        indexer_logits_dtype=torch.float32,
    )
    softmax = MHAConfig(
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=16,
        attn_tp_size=1,
    )
    linear = LinearAttnConfig(
        num_k_heads=2,
        num_v_heads=2,
        head_k_dim=16,
        head_v_dim=16,
        conv_kernel_size=4,
        layer_ids=(0,),
        tp_size=1,
        num_householder=1,
        decay_lower_bound=None,
    )

    def config(components):
        return AttnConfig(
            device="cuda",
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_quant_method="none",
            context_len=4096,
            max_bs=8,
            max_resident_requests=8,
            components=components,
            speculative_num_draft_tokens=8,
        )

    with saver.named_region("runtime_states"):
        dsa = DSABackend(config((dsa_spec,)), dsa_spec, kernel_page_size=64)
        dsa.init_cuda_graph_state(8)
        mamba = MambaAttnBackend(config((softmax, linear)), softmax)
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            model = DFlashDraftModel(
                PretrainedConfig(
                    hidden_size=128,
                    num_hidden_layers=0,
                    num_attention_heads=1,
                    num_key_value_heads=1,
                    head_dim=128,
                    intermediate_size=256,
                    rms_norm_eps=1e-6,
                    dflash_config={"target_layer_ids": [0], "block_size": 8},
                ),
                Mapping(rank=0, world_size=1),
            )
        template = torch.ones((16, 128), dtype=torch.bfloat16, device="cuda")
        lengths = torch.arange(8, dtype=torch.int32, device="cuda") + 33
        pages = torch.ones((8, 64), dtype=torch.int32, device="cuda")

    # Grow outside startup regions, then use a smaller view without replacing it.
    model._zeroed_residual(template[:4])
    residual = model._zeroed_residual(template)
    residual.fill_(7)
    small = model._zeroed_residual(template[:2])
    assert small.data_ptr() == residual.data_ptr()
    assert torch.equal(small.cpu(), torch.zeros((2, 128), dtype=torch.bfloat16))
    del small

    def prepare(bs):
        dsa.refresh_decode_metadata(bs, bs, lengths, pages)
        mamba._verify_scratch_grid(bs, 8)
        metadata = dsa.forward_decode_metadata
        expected = lengths[:bs].cpu().repeat_interleave(8)
        assert torch.equal(metadata._dsa_seq_lens_2d.cpu().view(-1), expected)
        causal = (lengths[:bs].cpu()[:, None] + torch.arange(8) - 7).reshape(-1)
        assert torch.equal(metadata._dsa_kv_seq_lens.cpu(), causal)
        assert torch.equal(
            mamba._verify_scratch_grid(bs, 8).cpu(),
            torch.arange(bs)[:, None] * 9 + torch.arange(1, 9)[None, :],
        )

    prepare(2)
    metadata = dsa.forward_decode_metadata
    pointers = (
        metadata._dsa_seq_lens_2d.data_ptr(),
        metadata._dsa_kv_seq_lens.data_ptr(),
    )
    plan = metadata._dsa_plan
    for num_extends in (1, 0, 2, 1):
        lengths.add_(1)
        dsa._publish_k_row_indexer_rows(metadata, lengths, 2, num_extends=num_extends)
        assert pointers == (
            metadata._dsa_seq_lens_2d.data_ptr(),
            metadata._dsa_kv_seq_lens.data_ptr(),
        )
        assert metadata._dsa_plan is plan
        assert torch.equal(
            metadata._dsa_seq_lens_2d.cpu().view(-1),
            lengths[:2].cpu().repeat_interleave(8),
        )
    prepare(2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
        dsa.refresh_decode_metadata(2, 2, lengths, pages, for_graph_replay=True)
        model._zeroed_residual(template[:2])
    torch.cuda.synchronize()

    for cycle in range(3):
        # New eager batch sizes after a prior release must use the same owner.
        prepare((3, 5, 8)[cycle])
        residual.fill_(cycle + 11)
        retained = [
            residual,
            *mamba._verify_base_cache.values(),
            *mamba._verify_grid_cache.values(),
        ]
        for metadata in dsa._dense_backend._decode_views_by_bs.values():
            retained.extend((metadata._dsa_seq_lens_2d, metadata._dsa_kv_seq_lens))
            if metadata._dsa_plan is not None:
                retained.append(metadata._dsa_plan.schedule)
        saved = [
            (value, value.data_ptr(), value.cpu().view(torch.uint8).clone())
            for value in retained
            if value is not None
        ]
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause("cuda_graph")
        saver.pause("weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume("weights")
        saver.resume("cuda_graph")
        for value, address, data in saved:
            assert value.data_ptr() == address
            assert torch.equal(value.cpu().view(torch.uint8), data)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(
            residual[:2].cpu(), torch.zeros((2, 128), dtype=torch.bfloat16)
        )
        prepare((3, 5, 8)[cycle])
    print("DRAFT_METADATA_RELEASE_RESTORE_OK cycles=3 ordinary_bytes=0")


def test_lazy_draft_metadata_release_resume():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA VMM memory saver hooks")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_draft_metadata_memory_saver import _check_lazy_buffers; _check_lazy_buffers()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
