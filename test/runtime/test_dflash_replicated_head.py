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

"""DFlash and regular DFlash2 share the target head across attention DP.

The regular DFlash2 path shares cross-DP head shards and exchanges per-shard
top-k candidates (or full logits when shard geometry does not qualify). Only
the monokernel fallback path retains a replicated head copy before cache
capacity is profiled.

The CPU tests use real heads, processor and shard geometry, substituting the
process group and, for bitwise drafting, the GPU GEMM.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

import tokenspeed.runtime.execution.drafter.dflash as dflash_drafter  # noqa: E402
from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2  # noqa: E402
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor  # noqa: E402
from tokenspeed.runtime.layers.vocab_parallel_embedding import (  # noqa: E402
    ParallelLMHead,
)

_VOCAB = 256
_HIDDEN = 8
_TP = 4


def _target_vocabulary(vocab_size: int = _VOCAB) -> torch.Tensor:
    """A vocabulary whose every row is distinguishable from every other, so a
    misplaced shard shows up as a wrong row rather than a wrong norm."""
    rows = torch.arange(vocab_size, dtype=torch.float32).unsqueeze(1)
    return (rows + torch.arange(_HIDDEN, dtype=torch.float32)) / vocab_size


def _target_head(
    rank: int,
    tp_size: int,
    *,
    vocab_size: int = _VOCAB,
    padding_size: int = 64,
    added_vocab: int = 0,
    dtype: torch.dtype = torch.float32,
) -> tuple[ParallelLMHead, torch.Tensor]:
    """One rank's shard of the target's head, with the vocabulary loaded."""
    org_vocab_size = vocab_size - added_vocab
    head = ParallelLMHead(
        vocab_size,
        _HIDDEN,
        bias=False,
        params_dtype=dtype,
        org_num_embeddings=org_vocab_size,
        padding_size=padding_size,
        tp_rank=rank,
        tp_size=tp_size,
        tp_group=tuple(range(tp_size)),
        prefix="lm_head",
    )
    vocabulary = _target_vocabulary(vocab_size).to(dtype)
    # The loader takes the base (org) block; an added-vocabulary block is
    # loaded separately, as a LoRA's would be.
    head.weight_loader(head.weight, vocabulary[:org_vocab_size])
    return head, vocabulary


def _processor(
    tp_size: int, *, dp_lm_head_tp: bool, vocab_size: int = _VOCAB
) -> LogitsProcessor:
    """The target's processor for that head's group."""
    if tp_size == 1:
        return LogitsProcessor(
            PretrainedConfig(vocab_size=vocab_size),
            skip_all_gather=True,
            attn_tp_size=1,
            dp_lm_head_tp=False,
        )
    return LogitsProcessor(
        PretrainedConfig(vocab_size=vocab_size),
        skip_all_gather=True,
        tp_rank=0,
        tp_size=tp_size,
        tp_group=tuple(range(tp_size)),
        attn_tp_size=1,
        dp_lm_head_tp=dp_lm_head_tp,
    )


@pytest.mark.parametrize("added_vocab,winner", [(4, 19), (36, 51)])
def test_greedy_dflash_uses_planned_logits_and_excludes_padding(
    monkeypatch, added_vocab, winner
):
    from tokenspeed.runtime.layers import logits_processor
    from tokenspeed.runtime.utils.env import global_server_args_dict

    vocab = 18 + added_vocab
    head, _ = _target_head(0, 2, vocab_size=vocab, added_vocab=added_vocab)
    processor = _processor(2, dp_lm_head_tp=True, vocab_size=vocab)
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")

    # The GPU plan produces the padded shard. Make padding the largest
    # value and put one real winner in each of the two vocabulary ranges.
    def project(layer, hidden, bias):
        logits = hidden.new_zeros((2, layer.weight.shape[0]))
        logits[:, 18:32] = 100
        logits[:, 32 + min(32, added_vocab) :] = 100
        logits[0, 3] = 2
        if added_vocab == 4:
            logits[1, 33] = 2
        return logits

    def exchange(local, group, *, input_split_sizes):
        peer = torch.full_like(local, 100)
        if added_vocab == 36:
            peer[:, 32:36] = 0
            peer[1, 33] = 2
        return torch.cat((local, peer), dim=1)

    class _GreedySampler:
        def propose(self, logits, *, step, out):
            assert logits.shape == (1, 2, vocab)
            assert logits.max().item() == 2
            return out.copy_(logits.argmax(dim=-1).T)

    monkeypatch.setattr(head.quant_method, "apply", project)
    monkeypatch.setattr(
        logits_processor, "token_all_gather", lambda x, group, counts: x
    )
    monkeypatch.setattr(logits_processor, "all_to_all_transpose", exchange)
    drafter = dflash_drafter.DFlash.__new__(dflash_drafter.DFlash)
    drafter.lm_head = head
    drafter.logits_processor = processor
    drafter._configure_target_head()
    drafter.spec_num_tokens = 2
    drafter.draft_sampler = _GreedySampler()
    ids = torch.zeros((2, 2), dtype=torch.int32)
    tokens = drafter._sample_native_block(
        torch.zeros(2, 2, _HIDDEN),
        ids,
        torch.empty_like(ids),
        base_ctx=SimpleNamespace(global_bs=[2, 0]),
    )
    assert tokens[:, 1].tolist() == [3, winner]


class _DraftModel(torch.nn.Module):
    """Stands in for the loaded draft network: the method reads its config
    only, and a draft checkpoint's vocabulary may differ from the target's."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.config = PretrainedConfig(vocab_size=vocab_size)


def _drafter(
    head: ParallelLMHead,
    processor: LogitsProcessor,
    *,
    draft_vocab_size: int = _VOCAB,
    monokernel: bool = True,
) -> DFlash2:
    """A drafter holding just the state the method under test reads.

    ``DFlash.__init__`` needs a model runner with loaded weights, an attention
    backend and a KV pool; the head replication reads none of that, so the
    instance is built without running it.
    """
    drafter = DFlash2.__new__(DFlash2)
    drafter.input_buffers = SimpleNamespace(max_bs=4)
    drafter.model = _DraftModel(draft_vocab_size)
    drafter.model.monokernel_state = object() if monokernel else None
    drafter.lm_head = head
    drafter.logits_processor = processor
    return drafter


def test_dflash2_shares_cross_dp_target_head_without_monokernels(
    gather_shards,
) -> None:
    """Without monokernels, DFlash2 shares the target's cross-DP head shards
    instead of replicating a full-vocabulary copy on every DP rank."""
    head, _ = _target_head(0, _TP)
    processor = _processor(_TP, dp_lm_head_tp=True)
    drafter = _drafter(head, processor, monokernel=False)

    drafter._configure_target_head()

    assert drafter._shares_dp_head is True
    assert drafter.lm_head is head
    assert drafter.logits_processor is processor
    assert gather_shards["calls"] == 0


def test_dflash2_shared_head_rejects_draft_vocab_wider_than_target(
    gather_shards,
) -> None:
    """Every rank rejects a draft vocabulary wider than the shared target head."""
    target_vocab = 248  # padded to 256 across TP=2 (rank 0: 128, rank 1: 120)
    for rank in range(2):
        head, _ = _target_head(rank, 2, vocab_size=target_vocab)
        processor = LogitsProcessor(
            PretrainedConfig(vocab_size=target_vocab),
            skip_all_gather=True,
            tp_rank=rank,
            tp_size=2,
            tp_group=(0, 1),
            attn_tp_size=1,
            dp_lm_head_tp=True,
        )
        drafter = _drafter(head, processor, draft_vocab_size=256, monokernel=False)
        with pytest.raises(ValueError, match="exceeds the shared target LM head"):
            drafter._configure_target_head()
    assert gather_shards["calls"] == 0


@pytest.mark.parametrize(
    ("target_vocab", "draft_vocab", "expected_fast_path"),
    [
        (256, 256, True),
        (248, 248, False),  # padded target (rank 0 has 128, rank 1 has 120)
        (256, 128, False),  # narrower draft vocabulary
    ],
)
def test_dflash2_shared_topk_plan_agrees_across_ranks(
    target_vocab: int,
    draft_vocab: int,
    expected_fast_path: bool,
) -> None:
    """Every rank in the LM-head TP group must choose the same collective path."""
    decisions = []
    for rank in range(2):
        head, _ = _target_head(rank, 2, vocab_size=target_vocab)
        processor = LogitsProcessor(
            PretrainedConfig(vocab_size=target_vocab),
            skip_all_gather=True,
            tp_rank=rank,
            tp_size=2,
            tp_group=(0, 1),
            attn_tp_size=1,
            dp_lm_head_tp=True,
        )
        drafter = _drafter(
            head, processor, draft_vocab_size=draft_vocab, monokernel=False
        )
        drafter.selector_top_k = 4
        drafter.draft_vocab_size = draft_vocab
        drafter._configure_target_head()
        drafter.candidate_logits_processor = LogitsProcessor(
            PretrainedConfig(vocab_size=draft_vocab),
            skip_all_gather=True,
            tp_rank=rank,
            tp_size=2,
            tp_group=(0, 1),
            attn_tp_size=1,
            dp_lm_head_tp=True,
        )
        decisions.append(drafter._plan_dp_shared_topk())
    assert decisions == [expected_fast_path, expected_fast_path]


def test_dflash2_shared_head_fp8_fallback_with_replicated_attention_tp_rows(
    monkeypatch,
) -> None:
    """When 1 < attn_tp_size < lm_head_tp_size, the full-logits fallback exchanges
    replicated DP rows via all_reduce and still projects through model.fp8_head."""
    from tokenspeed_kernel.ops.gemm import mv_fp8_weight

    from tokenspeed.runtime.layers import logits_processor
    from tokenspeed.runtime.layers.dense.fp8_weight_only import (
        quantize_fp8_weight_rows,
    )

    tp_size, attn_tp_size, vocab, top_k, num_steps = 4, 2, 248, 4, 3
    group = tuple(range(tp_size))
    gen = torch.Generator().manual_seed(41)
    weights = (torch.randn(vocab, _HIDDEN, generator=gen) * 0.25).bfloat16()
    full_q, full_scale = quantize_fp8_weight_rows(weights)

    heads = []
    drafters = []
    for rank in group:
        head = ParallelLMHead(
            vocab,
            _HIDDEN,
            bias=False,
            params_dtype=torch.bfloat16,
            padding_size=64,
            tp_rank=rank,
            tp_size=tp_size,
            tp_group=group,
        )
        head.requires_grad_(False)
        head.weight_loader(head.weight, weights)
        num_org = int(head.shard_indices.num_org_elements)
        q, scale = quantize_fp8_weight_rows(head.weight[:num_org])
        # Zero the 16-bit target head to ensure the fallback reads fp8_head.
        head.weight.data.zero_()
        processor = LogitsProcessor(
            PretrainedConfig(vocab_size=vocab),
            skip_all_gather=True,
            tp_rank=rank,
            tp_size=tp_size,
            tp_group=group,
            attn_tp_size=attn_tp_size,
            dp_lm_head_tp=True,
        )
        assert processor._row_replicas == attn_tp_size
        assert processor._row_replicas < processor.tp_size
        drafter = _drafter(head, processor, draft_vocab_size=vocab, monokernel=False)
        drafter.selector_top_k = top_k
        drafter.draft_vocab_size = vocab
        drafter.model.fp8_head = (q, scale)
        drafter._configure_target_head()
        drafter.candidate_logits_processor = processor
        drafter._use_dp_shared_topk = drafter._plan_dp_shared_topk()
        assert drafter._shares_dp_head is True
        assert drafter._use_dp_shared_topk is False
        heads.append((head, q, scale))
        drafters.append(drafter)

    for global_bs in ([2, 2, 1, 1], [2, 2, 0, 0]):
        dp_hiddens = [
            torch.randn(
                global_bs[dp * attn_tp_size],
                num_steps,
                _HIDDEN,
                generator=torch.Generator().manual_seed(300 + dp),
                dtype=torch.bfloat16,
            )
            for dp in range(tp_size // attn_tp_size)
        ]
        # Reconstruct the all_reduced [sum(dp_counts) * num_steps, hidden] table.
        reduced_rows = torch.cat([h.reshape(-1, _HIDDEN) for h in dp_hiddens], dim=0)
        # Precompute each rank's padded FP8 shard logits for all_gather_single.
        shard_logits = []
        for head, q, scale in heads:
            cols = int(head.num_embeddings_per_partition)
            out = mv_fp8_weight(reduced_rows, q, scale)
            if out.shape[1] < cols:
                out = torch.nn.functional.pad(out, (0, cols - out.shape[1]))
            shard_logits.append(out)
        gathered_table = torch.cat(shard_logits, dim=0)

        current_rank = 0
        all_reduced_inputs: list[torch.Tensor] = []

        def fake_all_reduce(tensor, pg):
            assert pg == group
            assert tensor.shape == reduced_rows.shape
            all_reduced_inputs.append(tensor.clone())
            return reduced_rows.clone()

        def fake_all_gather_single(out, local, pg):
            assert pg == group
            assert out.shape == gathered_table.shape
            torch.testing.assert_close(
                local, shard_logits[current_rank], rtol=0, atol=0
            )
            out.copy_(gathered_table)

        monkeypatch.setattr(logits_processor, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(
            logits_processor, "all_gather_single", fake_all_gather_single
        )

        for rank in group:
            current_rank = rank
            dp = rank // attn_tp_size
            proposal_hidden = dp_hiddens[dp]
            cand_ids, cand_vals = drafters[rank]._dp_shared_candidates(
                proposal_hidden, global_bs, global_bs
            )
            rows = global_bs[rank]
            if rows == 0:
                assert cand_ids.shape == (0, top_k)
                assert cand_vals.shape == (0, top_k)
                continue
            ref_logits = mv_fp8_weight(
                proposal_hidden.reshape(-1, _HIDDEN), full_q, full_scale
            ).float()
            expected_vals = torch.topk(ref_logits, top_k, dim=-1, sorted=True).values
            actual_vals = cand_vals.sort(dim=-1, descending=True).values
            torch.testing.assert_close(actual_vals, expected_vals, rtol=0, atol=0)
            torch.testing.assert_close(
                ref_logits.gather(-1, cand_ids), cand_vals, rtol=0, atol=0
            )
            assert (cand_ids.sort(dim=-1).values.diff(dim=-1) > 0).all()
        assert len(all_reduced_inputs) == tp_size
        torch.testing.assert_close(
            torch.stack(all_reduced_inputs, dim=0).sum(dim=0),
            reduced_rows,
            rtol=0,
            atol=0,
        )


@pytest.fixture
def gather_shards(monkeypatch):
    """Substitute the one missing piece: the group collective.

    Returns a recorder the test fills with the other ranks' shards; the
    patched gather concatenates them in rank order around the calling rank's
    own, which is what ``all_gather(..., dim=0)`` produces.
    """
    state: dict[str, object] = {"shards": None, "calls": 0}

    def fake_all_gather(tensor, group, dim=-1):
        state["calls"] = int(state["calls"]) + 1
        assert group == tuple(group), "the gather takes the head's TP group"
        assert dim == 0, "vocabulary shards concatenate along the row axis"
        shards = state["shards"]
        if shards is None:
            raise AssertionError("the test must register the group's shards")
        return torch.cat(list(shards), dim=dim)

    monkeypatch.setattr(dflash_drafter, "all_gather", fake_all_gather)
    return state


def test_a_replicated_head_is_left_alone(gather_shards) -> None:
    """``dp_lm_head_tp`` false is every other layout: the draft keeps the
    target's head and processor, and no collective is attempted."""
    head, _ = _target_head(0, 1)
    processor = _processor(1, dp_lm_head_tp=False)
    drafter = _drafter(head, processor)

    drafter._configure_target_head()

    assert drafter.lm_head is head
    assert drafter.logits_processor is processor
    assert gather_shards["calls"] == 0


def test_a_vocab_sharded_head_without_attention_dp_is_left_alone(
    gather_shards,
) -> None:
    """A head sharded over ranks that hold the SAME rows needs no replication:
    the target's forward and the drafter enter that group alike, so the
    draft can gather the logits in the same group."""
    head, _ = _target_head(0, _TP)
    processor = _processor(_TP, dp_lm_head_tp=False)
    drafter = _drafter(head, processor)

    drafter._configure_target_head()

    assert drafter.lm_head is head
    assert drafter.logits_processor is processor
    assert gather_shards["calls"] == 0


def test_the_draft_head_holds_the_whole_vocabulary(gather_shards) -> None:
    """The gathered shards reconstruct the target's vocabulary exactly, in
    order: the draft's token ids must mean what the target's do."""
    heads = [_target_head(rank, _TP) for rank in range(_TP)]
    vocabulary = heads[0][1]
    gather_shards["shards"] = [head.weight.detach() for head, _ in heads]
    drafter = _drafter(heads[0][0], _processor(_TP, dp_lm_head_tp=True))

    drafter._configure_target_head()

    assert drafter.lm_head is not heads[0][0]
    torch.testing.assert_close(
        drafter.lm_head.weight.detach(), vocabulary, rtol=0, atol=0
    )


def test_the_draft_processor_needs_no_collective(gather_shards) -> None:
    """The replicated head provides all candidate scores on one rank."""
    heads = [_target_head(rank, _TP) for rank in range(_TP)]
    gather_shards["shards"] = [head.weight.detach() for head, _ in heads]
    target_processor = _processor(_TP, dp_lm_head_tp=True)
    drafter = _drafter(heads[0][0], target_processor)

    drafter._configure_target_head()

    processor = drafter.logits_processor
    assert processor is not target_processor
    assert processor.tp_size == 1
    assert not processor.dp_lm_head_tp
    assert not processor.do_argmax
    assert drafter.lm_head.tp_size == 1


def test_the_draft_head_keeps_the_target_vocabulary_width(gather_shards) -> None:
    """The head is the TARGET's, so the rebuilt processor must carry the
    target's vocabulary: it slices its logits to ``config.vocab_size``, and a
    draft checkpoint's own count would cut the wrong width."""
    draft_vocab_size = _VOCAB // 2
    heads = [_target_head(rank, _TP) for rank in range(_TP)]
    gather_shards["shards"] = [head.weight.detach() for head, _ in heads]
    drafter = _drafter(
        heads[0][0],
        _processor(_TP, dp_lm_head_tp=True),
        draft_vocab_size=draft_vocab_size,
    )

    drafter._configure_target_head()

    assert drafter.model.config.vocab_size == draft_vocab_size
    assert drafter.logits_processor.config.vocab_size == _VOCAB
    assert drafter.lm_head.num_embeddings == _VOCAB


def test_the_draft_head_matches_the_target_row_for_row(gather_shards) -> None:
    """The replicated head produces the logits the sharded one would, which is
    the equivalence the replacement rests on."""
    heads = [_target_head(rank, _TP) for rank in range(_TP)]
    shards = [head.weight.detach() for head, _ in heads]
    gather_shards["shards"] = shards
    drafter = _drafter(heads[0][0], _processor(_TP, dp_lm_head_tp=True))

    drafter._configure_target_head()

    hidden = torch.randn(3, _HIDDEN)
    sharded = torch.cat([hidden @ shard.T for shard in shards], dim=-1)
    replicated = hidden @ drafter.lm_head.weight.detach().T
    torch.testing.assert_close(replicated, sharded, rtol=0, atol=0)
    assert replicated.argmax(dim=-1).equal(sharded.argmax(dim=-1))


def test_a_padded_vocabulary_keeps_the_shards_row_geometry(gather_shards) -> None:
    """A vocabulary that is not a multiple of the head's padding: the shards
    are padded blocks, so the gather returns ``num_embeddings_padded`` rows
    rather than ``vocab_size``, and the replicated head must hold the same
    count or the vocabulary lands at shifted indices."""
    vocab_size = _VOCAB - 8  # 248: padded to 256, so 62 rows per shard
    heads = [_target_head(rank, _TP, vocab_size=vocab_size) for rank in range(_TP)]
    gather_shards["shards"] = [head.weight.detach() for head, _ in heads]
    source = heads[0][0]
    assert source.num_embeddings_padded > vocab_size
    drafter = _drafter(
        source,
        _processor(_TP, dp_lm_head_tp=True, vocab_size=vocab_size),
        draft_vocab_size=vocab_size,
    )

    drafter._configure_target_head()

    replicated = drafter.lm_head
    assert replicated.weight.shape[0] == source.num_embeddings_padded
    assert replicated.num_embeddings_padded == source.num_embeddings_padded
    # The vocabulary's own rows survive; the padding tail is not part of it.
    torch.testing.assert_close(
        replicated.weight.detach()[:vocab_size],
        _target_vocabulary(vocab_size),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("monokernel", [True, False])
def test_an_added_vocabulary_head_is_refused(gather_shards, monokernel: bool) -> None:
    """An added-vocabulary block sits after each rank's PADDED org block, so
    concatenating the shards does not yield one contiguous vocabulary. Refused
    at setup on every rank rather than silently drafting shifted token ids."""
    for rank in range(_TP):
        head, _ = _target_head(rank, _TP, added_vocab=16)
        assert head.num_added_embeddings == 16
        processor = LogitsProcessor(
            PretrainedConfig(vocab_size=_VOCAB),
            skip_all_gather=True,
            tp_rank=rank,
            tp_size=_TP,
            tp_group=tuple(range(_TP)),
            attn_tp_size=1,
            dp_lm_head_tp=True,
        )
        drafter = _drafter(head, processor, monokernel=monokernel)
        with pytest.raises(ValueError, match="added-vocabulary"):
            drafter._configure_target_head()


def test_a_quantized_head_is_refused(gather_shards) -> None:
    """The draft matmuls the gathered rows directly, so packed bytes are not
    the vocabulary's values."""
    head, _ = _target_head(0, _TP)
    packed = torch.nn.Parameter(
        torch.zeros_like(head.weight, dtype=torch.uint8), requires_grad=False
    )
    head.weight = packed
    drafter = _drafter(head, _processor(_TP, dp_lm_head_tp=True))

    with pytest.raises(ValueError, match="unquantized"):
        drafter._configure_target_head()


def test_a_short_gather_is_refused(gather_shards) -> None:
    """A gather that returns fewer rows than the vocabulary means the group's
    shards did not all arrive; drafting on a truncated head would emit token
    ids the target never holds."""
    heads = [_target_head(rank, _TP) for rank in range(_TP)]
    gather_shards["shards"] = [head.weight.detach() for head, _ in heads[:-1]]
    drafter = _drafter(heads[0][0], _processor(_TP, dp_lm_head_tp=True))

    with pytest.raises(ValueError, match="gathered LM head holds"):
        drafter._configure_target_head()
