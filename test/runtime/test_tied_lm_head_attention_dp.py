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

"""A tied LM head under attention DP returns logits over the whole vocabulary.

The tied head is the embedding, vocab-sharded over attention TP. Four gloo
ranks on CPU form two attention-DP groups of attention TP 2; each group's
logits must equal its rows times the whole embedding table.
"""

import os
import socket
import sys

import pytest
import torch
import torch.multiprocessing as mp
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu", exclusive_group="process-groups")

WORLD = 4
ATTN_TP = 2
VOCAB = 256
HIDDEN = 32


def _open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class _Backbone(nn.Module):
    """The part of a backbone a tied head reads: its vocab-parallel embedding."""

    def __init__(self, config, *, mapping, quant_config, prefix):
        from tokenspeed.runtime.layers.vocab_parallel_embedding import (
            VocabParallelEmbedding,
        )

        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
            prefix=f"{prefix}.embed_tokens",
        )


def _rank(rank: int, port: int, lm_head_tp_size: int | None) -> None:
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM
    from tokenspeed.runtime.utils.env import global_server_args_dict

    class TiedLM(BaseCausalLM):
        model_cls = _Backbone

    mapping = Mapping(
        rank=rank,
        world_size=WORLD,
        attn_tp_size=ATTN_TP,
        attn_dp_size=WORLD // ATTN_TP,
        lm_head_tp_size=lm_head_tp_size,
    )
    pg_manager.init_distributed(
        mapping, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
    )
    group = mapping.attn.tp_group
    pg_manager.init_process_group(group, backend="gloo")
    pg_manager.register_process_group(
        "nccl", group, pg_manager.get_process_group("gloo", group)
    )
    global_server_args_dict.update(
        logprob_order="torch", numerics="auto", mapping=mapping
    )
    config = PretrainedConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, tie_word_embeddings=True
    )

    if lm_head_tp_size is not None and lm_head_tp_size != ATTN_TP:
        with pytest.raises(ValueError, match="tied LM head"):
            TiedLM(config, mapping)
        torch.distributed.destroy_process_group()
        return

    model = TiedLM(config, mapping)
    table = torch.randn(VOCAB, HIDDEN, generator=torch.Generator().manual_seed(0))
    shard = model.lm_head.shard_indices
    start, end = shard.org_vocab_start_index, shard.org_vocab_end_index
    with torch.no_grad():
        model.lm_head.weight[: end - start].copy_(table[start:end])
    # Each attention-DP group has its own rows, the same on its TP ranks.
    rows = torch.Generator().manual_seed(1 + mapping.attn.dp_rank)
    hidden = torch.randn(3, HIDDEN, generator=rows)

    logits = model.logits_processor._get_logits(
        hidden, model.lm_head, None, require_full_vocab=True
    )

    assert logits.shape[1] >= VOCAB
    torch.testing.assert_close(
        logits[:, :VOCAB], hidden @ table.T, rtol=1e-5, atol=1e-5
    )
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "lm_head_tp_size", [None, ATTN_TP, WORLD], ids=["default", "attn_tp", "world"]
)
def test_tied_head_gathers_the_vocabulary_under_attention_dp(lm_head_tp_size):
    mp.spawn(_rank, args=(_open_port(), lm_head_tp_size), nprocs=WORLD, join=True)
