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

"""A draft's FP8 copy of the shared LM head (``--speculative-draft-lm-head-
quantization fp8_weight_only``) lives in the ``weights`` region
(``docs/design/event-loop.md``): made by the GLM-5.3-Flash MTP draft inside
``weights_region`` as the drafter factory does, it leaves no ordinary Torch
allocator segment behind across repeated ``weights`` release cycles, and after
each resume the draft projects the same logits from the same addresses."""

import os
import sys

import pytest
import torch
import torch.multiprocessing as mp

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

# mp.spawn: the memory saver hooks the allocator of a fresh process.
register_cuda_ci(est_time=60, suite="runtime-1gpu", exclusive_group="process-groups")


def _ordinary_bytes(device: torch.device) -> int:
    """Bytes held by ordinary Torch allocator segments on ``device``."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _worker(rank: int, release_cycles: int) -> None:
    from tokenspeed.runtime.configs.glm53_flash_config import (
        Glm53FlashConfig,
        Glm53FlashTextConfig,
    )
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.weight_loader import weights_region
    from tokenspeed.runtime.layers.dense.fp8_weight_only import Fp8WeightOnlyLMHead
    from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.models.glm53_flash_nextn import (
        Glm53FlashForConditionalGenerationNextN,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.server_args import ServerArgs
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    del rank
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    mapping = Mapping(rank=0, world_size=1)
    global_server_args_dict["mapping"] = mapping
    global_server_args_dict["attention_backend"] = "dsa"
    global_server_args_dict["ep_num_redundant_experts"] = 0
    global_server_args_dict["enable_memory_saver"] = True
    server_args = ServerArgs(model="test-model")
    saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))

    # A tiny GLM-5.3-Flash draft with a head wide enough for the FP8-weight
    # GEMV (K >= 64).
    vocab, hidden = 1024, 256
    text_config = Glm53FlashTextConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=32,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=4,
        q_lora_rank=8,
        qk_head_dim=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        index_topk=8,
        index_head_dim=8,
        index_n_heads=2,
        index_kpool=4,
        linear_attn_config={
            "num_heads": 2,
            "head_dim": 8,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "kda_layers": [0, 1, 2],
            "full_attn_layers": [3],
        },
        layer_types=["linear_attention"] * 3 + ["deepseek_sparse_attention"],
        mlp_layer_types=["dense", "dense", "dense", "sparse"],
        indexer_types=["full"] * 4,
    )
    draft = Glm53FlashForConditionalGenerationNextN(
        Glm53FlashConfig(text_config=text_config.to_dict()), mapping
    )
    generator = torch.Generator(device="cuda").manual_seed(11)
    with weights_region(saver, server_args, is_draft_worker=False):
        target = ParallelLMHead(
            vocab,
            hidden,
            params_dtype=torch.bfloat16,
            tp_rank=0,
            tp_size=1,
            tp_group=(0,),
        ).cuda()
        with torch.no_grad():
            target.weight.copy_(
                torch.randn(target.weight.shape, device="cuda", generator=generator)
                * 0.05
            )
        embed = torch.zeros(vocab, hidden, device="cuda", dtype=torch.bfloat16)
    with saver.named_region("executor_inputs"):
        hidden_states = torch.randn(
            6, hidden, device="cuda", generator=generator
        ).bfloat16()
    draft.set_embed_and_head(embed, target.weight)
    # The drafter factory's order: share the target's head, then quantize the
    # draft's copy of it in the draft's weights region.
    with weights_region(saver, server_args, is_draft_worker=True):
        draft.quantize_lm_head("fp8_weight_only")
    head = draft.lm_head
    assert isinstance(head, Fp8WeightOnlyLMHead)

    metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)

    def logits() -> torch.Tensor:
        out = draft.logits_processor._get_logits(
            hidden_states, head, metadata, require_full_vocab=False
        )
        return out.cpu()

    first = logits()
    addresses = [head.weight.data_ptr(), head.weight_scale.data_ptr()]
    for cycle in range(release_cycles):
        torch.cuda.synchronize(device)
        # Match DeviceHandle.empty_cache after eager GEMMs drain.
        torch._C._cuda_clearCublasWorkspaces()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        released = _ordinary_bytes(device)
        assert released == 0, (cycle, released)
        saver.resume(tag="weights")
        assert [head.weight.data_ptr(), head.weight_scale.data_ptr()] == addresses
        assert torch.equal(logits(), first), cycle
    torch.cuda.synchronize(device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_fp8_draft_head_copy_keeps_no_ordinary_memory_across_release():
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        mp.spawn(_worker, args=(3,), nprocs=1, join=True)
