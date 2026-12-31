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

"""DSpark's semi-autoregressive proposal and the verify-side state commit.

The draft's backbone pass is non-autoregressive: all block positions are
computed at once from one anchor plus mask tokens. The only thing carrying
token-level dependence inside the block is the Markov head, which adds a
learned bigram bias conditioned on the *previously proposed* token. These tests
pin that chaining, the vocab-shard handling of the bias, and the fact that K3's
recurrent KDA state still gets committed after a DSpark verify.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.execution.drafter.dspark import DSpark
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.models.dspark import VanillaMarkov
from tokenspeed.runtime.utils.env import global_server_args_dict

VOCAB = 32
RANK = 4
HIDDEN = 6


def _drafter(spec_num_tokens: int = 8, vocab: int = VOCAB) -> DSpark:
    """A DSpark drafter shell carrying only the proposal state."""
    drafter = DSpark.__new__(DSpark)
    drafter._shares_dp_head = False
    drafter.spec_num_tokens = spec_num_tokens
    drafter.lm_head = None
    drafter.draft_sampler = None
    drafter._samples_vocab_shard = False
    drafter._greedy_workspace = None
    drafter._greedy_keys = drafter._greedy_gathered_keys = None
    torch.manual_seed(0)
    head = VanillaMarkov(vocab_size=vocab, markov_rank=RANK)
    drafter.markov_head = head
    return drafter


# --------------------------------------------------------------------------
# Draft prefill capture gate
# --------------------------------------------------------------------------


@pytest.mark.parametrize("declares", [False, True])
@pytest.mark.parametrize("prefill_disabled", [False, True])
@pytest.mark.parametrize("decode_disabled", [False, True])
def test_draft_prefill_capture_uses_the_resolved_prefill_gate(
    monkeypatch, prefill_disabled, decode_disabled, declares
):
    from tokenspeed.runtime.execution import model_executor
    from tokenspeed.runtime.execution.memory_delta import (
        NULL_MEMORY_DELTA_OBSERVER,
    )

    monkeypatch.setattr(model_executor, "workspace_pool", Mock())
    # A real instance, so the gate resolves the production property.
    executor = model_executor.ModelExecutor.__new__(model_executor.ModelExecutor)
    executor.device = "cuda"
    executor.config = SimpleNamespace(enable_cudagraph_gc=False)
    executor.forward_step = Mock(disable=decode_disabled)
    executor.prefill_graph = Mock(disable=prefill_disabled)
    # Explicit: a bare Mock answers truthily, so the gate below would hold anyway.
    # DSpark records no extend-round graphs (the base drafter's empty plan).
    executor.drafter = Mock(
        captures_prefill_graph=declares, **{"extend_graph_plan.return_value": {}}
    )
    model_executor.ModelExecutor.capture_graphs(
        executor, entries=None, observer=NULL_MEMORY_DELTA_OBSERVER
    )
    executor.drafter.capture_extend_graphs.assert_not_called()
    if prefill_disabled or not declares:
        executor.drafter.capture_prefill_graph.assert_not_called()
    else:
        # The drafter's own graph is a measured ladder of its own.
        executor.drafter.capture_prefill_graph.assert_called_once()
        (stream, _observer), _ = executor.drafter.capture_prefill_graph.call_args
        assert stream is executor.forward_step.stream


# --------------------------------------------------------------------------
# The Markov bias
# --------------------------------------------------------------------------


def test_bias_matches_the_heads_own_step_bias() -> None:
    drafter = _drafter()
    prev = torch.tensor([3, 17])
    bias_fn = drafter._make_step_bias_fn(prev)

    produced = bias_fn(0, VOCAB)
    expected = drafter.markov_head.compute_step_bias(prev)
    torch.testing.assert_close(produced, expected)


def test_bias_slices_match_the_full_bias() -> None:
    """A vocab-parallel shard must see exactly its own slice of the bias."""
    drafter = _drafter()
    prev = torch.tensor([5, 5, 9])
    bias_fn = drafter._make_step_bias_fn(prev)
    full = bias_fn(0, VOCAB)

    for start, count in ((0, 8), (8, 8), (24, 8)):
        torch.testing.assert_close(
            bias_fn(start, count), full[:, start : start + count]
        )


def test_out_of_range_previous_tokens_do_not_index_past_the_embedding() -> None:
    """An invalid warmup anchor must be bounded before the embedding lookup."""
    drafter = _drafter()
    for prev in (
        torch.tensor([-1, 0]),
        torch.tensor([VOCAB, VOCAB + 500]),
        torch.tensor([-7, VOCAB * 3]),
    ):
        bias = drafter._make_step_bias_fn(prev)(0, VOCAB)
        assert bias.shape == (2, VOCAB)
        assert torch.isfinite(bias).all()


def test_clamping_maps_to_the_boundary_rows() -> None:
    drafter = _drafter()
    clamped = drafter._make_step_bias_fn(torch.tensor([-4, VOCAB + 9]))(0, VOCAB)
    expected = drafter._make_step_bias_fn(torch.tensor([0, VOCAB - 1]))(0, VOCAB)
    torch.testing.assert_close(clamped, expected)


def test_bias_is_zero_beyond_the_markov_vocabulary() -> None:
    """The target lm_head's added-vocab shard has no Markov row to read.

    Biasing it with whatever memory follows markov_w2 would let padding tokens
    win the argmax, so the added shard must compete unbiased.
    """
    drafter = _drafter()
    bias_fn = drafter._make_step_bias_fn(torch.tensor([1, 2]))

    beyond = bias_fn(VOCAB, 4)
    assert beyond.shape == (2, 4)
    assert torch.all(beyond == 0)


def test_bias_straddling_the_vocab_edge_is_partly_real_partly_zero() -> None:
    drafter = _drafter()
    prev = torch.tensor([7])
    bias_fn = drafter._make_step_bias_fn(prev)
    full = bias_fn(0, VOCAB)

    straddling = bias_fn(VOCAB - 3, 6)
    torch.testing.assert_close(straddling[:, :3], full[:, VOCAB - 3 :])
    assert torch.all(straddling[:, 3:] == 0)


# --------------------------------------------------------------------------
# The proposal chain
# --------------------------------------------------------------------------


def _install_recording_sampler(drafter: DSpark, weight: torch.Tensor) -> None:
    """Project with a real head and use a CPU reference for the GPU sampler."""
    from tokenspeed.runtime.layers.linear import ReplicatedLinear
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor

    drafter.lm_head = ReplicatedLinear(
        HIDDEN, VOCAB, bias=False, quant_config=None, prefix="lm_head"
    )
    drafter.lm_head.weight.data.copy_(weight)
    drafter.logits_processor = LogitsProcessor(
        SimpleNamespace(model_type="test", vocab_size=VOCAB),
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    drafter.draft_sampler = _RecordingSampler()


def test_dspark_refuses_unrecorded_proposals() -> None:
    drafter = _replicated_head_drafter(4)
    drafter.draft_sampler = None
    block = torch.zeros(2, 3, dtype=torch.int32)
    out = torch.full((2, 4), -1, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="bound proposal sampler"):
        drafter._sample_block(torch.zeros(2, 3, HIDDEN), block, out)
    assert (out == -1).all()


def test_anchor_is_copied_and_drafts_fill_the_rest_of_the_block() -> None:
    spec = 8
    drafter = _drafter(spec_num_tokens=spec)
    torch.manual_seed(1)
    lm_head = torch.randn(VOCAB, HIDDEN)
    _install_recording_sampler(drafter, lm_head)

    bs = 2
    draft_hidden = torch.randn(bs, spec - 1, HIDDEN)
    block_ids = torch.full((bs, spec - 1), 11, dtype=torch.int32)
    block_ids[:, 0] = torch.tensor([4, 9], dtype=torch.int32)
    next_tokens = torch.zeros((bs, spec), dtype=torch.int32)

    out = drafter._sample_block(draft_hidden, block_ids, next_tokens)

    # Column 0 is the anchor verbatim; the remaining 7 are proposals.
    assert out[:, 0].tolist() == [4, 9]
    assert out.shape == (bs, spec)


def test_each_step_reads_the_hidden_one_position_back() -> None:
    """Block position k is proposed from draft_hidden[k-1], not [k].

    This is the off-by-one PR #829's last commit fixed; getting it wrong shifts
    every draft by one position and quietly halves acceptance.
    """
    spec = 4
    drafter = _drafter(spec_num_tokens=spec)
    lm_head = torch.zeros(VOCAB, HIDDEN)
    # Make position p's hidden select token p deterministically.
    for p in range(spec - 1):
        lm_head[p, p % HIDDEN] = 1.0
    drafter.markov_head.markov_w2.weight.data.zero_()

    draft_hidden = torch.zeros(1, spec - 1, HIDDEN)
    for p in range(spec - 1):
        draft_hidden[0, p, p % HIDDEN] = 10.0

    _install_recording_sampler(drafter, lm_head)
    next_tokens = torch.zeros((1, spec), dtype=torch.int32)
    block_ids = torch.zeros((1, spec - 1), dtype=torch.int32)

    out = drafter._sample_block(draft_hidden, block_ids, next_tokens)
    # Token at column k came from hidden row k-1, which selects token k-1.
    assert out[0, 1:].tolist() == [0, 1, 2]


def test_the_chain_conditions_on_the_previous_proposal() -> None:
    """Changing only the anchor must change the downstream proposals.

    If the Markov bias were dropped, the block would be a pure function of the
    hidden states and the anchor would not propagate at all.
    """
    spec = 5
    torch.manual_seed(3)
    lm_head = torch.randn(VOCAB, HIDDEN)
    draft_hidden = torch.randn(1, spec - 1, HIDDEN)

    proposals = []
    for anchor in (2, 21):
        drafter = _drafter(spec_num_tokens=spec)
        # A strong, token-dependent bias so the chain is visible.
        drafter.markov_head.markov_w1.weight.data.normal_(0.0, 3.0)
        drafter.markov_head.markov_w2.weight.data.normal_(0.0, 3.0)
        _install_recording_sampler(drafter, lm_head)
        block_ids = torch.zeros((1, spec - 1), dtype=torch.int32)
        block_ids[0, 0] = anchor
        next_tokens = torch.zeros((1, spec), dtype=torch.int32)
        proposals.append(
            drafter._sample_block(draft_hidden, block_ids, next_tokens).clone()
        )

    assert proposals[0][0, 1:].tolist() != proposals[1][0, 1:].tolist()


def test_proposals_are_valid_token_ids() -> None:
    """Every proposed token must fit the target vocabulary."""
    spec = 6
    drafter = _drafter(spec_num_tokens=spec)
    _install_recording_sampler(drafter, torch.randn(VOCAB, HIDDEN))
    out = drafter._sample_block(
        torch.randn(1, spec - 1, HIDDEN),
        torch.zeros((1, spec - 1), dtype=torch.int32),
        torch.zeros((1, spec), dtype=torch.int32),
    )
    assert 0 <= int(out.min()) and int(out.max()) < VOCAB


class _ShardIndices:
    def __init__(self, num_org: int, start: int) -> None:
        self.num_org_elements = num_org
        self.org_vocab_start_index = start


class _ShardedHead:
    """Enough of a vocab-parallel head for the block projection to run.

    The shard of an ``org_vocab_size``-token vocabulary starts at ``start``.
    """

    def __init__(
        self, weight: torch.Tensor, start: int = 0, org_vocab_size: int = VOCAB
    ) -> None:
        self.weight = weight
        self.shard_indices = _ShardIndices(weight.shape[0], start)
        self.org_vocab_size = org_vocab_size


def test_the_walk_feeds_each_round_its_own_positions_hoisted_slice() -> None:
    """The whole proposal walk must hand round k the hoisted projection of
    position k-1, allowing float32 GEMM rounding across batch shapes."""
    torch.manual_seed(11)
    drafter = _drafter()
    weight = torch.randn(VOCAB, HIDDEN)
    _install_recording_sampler(drafter, weight)
    drafter.markov_head.markov_w2.weight.data.zero_()
    hidden = torch.randn(3, drafter.spec_num_tokens, HIDDEN)
    ids = torch.zeros(3, drafter.spec_num_tokens, dtype=torch.long)
    block = torch.randint(0, VOCAB, (3, drafter.spec_num_tokens))
    drafter._sample_block(hidden, block, ids)

    received = drafter.draft_sampler.steps
    assert [step for step, _ in received] == list(range(drafter.spec_num_tokens - 1))
    for step, got in received:
        want = hidden[:, step, :].to(weight.dtype) @ weight.T
        torch.testing.assert_close(got, want)


def test_the_block_projection_matches_projecting_each_position() -> None:
    """The walk is semi-autoregressive, so the projection is hoisted out of it
    while the bias and the argmax stay behind. A layout slip here would feed
    each position another position's logits and go unnoticed: every proposal
    would still be a valid token id."""
    rows, positions = 3, 8
    drafter = _drafter(spec_num_tokens=positions)
    torch.manual_seed(1)
    weight = torch.randn(VOCAB, HIDDEN)
    drafter.lm_head = _ShardedHead(weight)
    draft_hidden = torch.randn(rows, positions, HIDDEN)

    block = drafter._block_base_logits(draft_hidden, full_vocab=False)

    assert block is not None
    assert block.shape == (positions, rows, VOCAB)
    for k in range(positions):
        expected = torch.matmul(draft_hidden[:, k, :], weight.T)
        assert torch.allclose(block[k], expected, atol=1e-5), f"position {k}"


def test_the_block_projection_keeps_an_empty_vocab_shard() -> None:
    drafter = _drafter(spec_num_tokens=4)
    drafter.lm_head = _ShardedHead(torch.randn(0, HIDDEN))
    logits = drafter._block_base_logits(torch.randn(2, 3, HIDDEN), full_vocab=False)
    torch.testing.assert_close(logits, torch.empty(3, 2, 0))


def _replicated_head_drafter(positions: int) -> DSpark:
    """Attention DP without LM-head TP: the target's head is replicated."""
    drafter = _drafter(spec_num_tokens=positions)
    torch.manual_seed(5)
    _install_recording_sampler(drafter, torch.randn(VOCAB, HIDDEN))
    return drafter


def test_a_replicated_head_step_takes_the_hoisted_projection() -> None:
    """The step adds the bias to the supplied projection instead of projecting
    the hidden state again, and reads it in the block's positions-strided
    layout."""
    rows, positions = 3, 4
    drafter = _replicated_head_drafter(positions)
    torch.manual_seed(11)
    hidden = torch.randn(rows, positions - 1, HIDDEN)
    drafter.markov_head.markov_w2.weight.data.zero_()
    projected = drafter._block_base_logits(hidden, full_vocab=True)
    target = (projected.argmax(-1) + 1) % VOCAB
    block = torch.nn.functional.one_hot(target.T, VOCAB).float().transpose(0, 1)
    assert not block[1].is_contiguous()
    ids = torch.zeros(rows, positions, dtype=torch.int32)
    out = drafter._sample_block(hidden, ids, torch.empty_like(ids), block_logits=block)
    assert torch.equal(out[:, 1:].long(), target.T)


# --------------------------------------------------------------------------
# Sampled steps on the vocabulary shard
# --------------------------------------------------------------------------


class _RecordingShardSampler:
    """Records each step's shard and proposes its lowest-id maximum."""

    def __init__(self, start: int) -> None:
        self.start = start
        self.steps: list[tuple[int, torch.Tensor]] = []

    def propose_vocab_shard(self, shard, *, step: int) -> torch.Tensor:
        self.steps.append((step, shard.logits.clone()))
        return (torch.argmax(shard.logits, dim=-1) + self.start).to(torch.int32)


def _shard_sampling_drafter(spec: int, start: int, columns: int):
    """A CUDA shard walk over BF16 eighths, so every logit is exact."""
    drafter = _drafter(spec_num_tokens=spec)
    markov = drafter.markov_head
    markov.markov_w1.weight.data = _eighths(VOCAB, RANK, seed=7)
    markov.markov_w2.weight.data = _eighths(VOCAB, RANK, seed=8)
    drafter.markov_head = markov.to("cuda")
    drafter.lm_head = _ShardedHead(
        _eighths(columns, HIDDEN, seed=9).cuda(), start=start
    )
    drafter.logits_processor = Mock()
    drafter.logits_processor.sampled_vocab_shard = lambda logits, head: (
        SimpleNamespace(logits=logits, head=head)
    )
    drafter.draft_sampler = _RecordingShardSampler(start)
    drafter._samples_vocab_shard = True
    return drafter


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the shard walk's logits are a GPU kernel"
)
def test_sampled_steps_sample_the_biased_shard_of_their_own_position() -> None:
    """Step k samples position k-1's shard logits plus the previous bias.

    The bias is the Markov head's for the token step k-1 proposed, over this
    rank's columns only.
    """
    spec, start, columns = 5, 8, 8
    drafter = _shard_sampling_drafter(spec, start, columns)
    hidden = _eighths(2, spec, HIDDEN, seed=10).cuda()
    block = torch.zeros((2, spec), dtype=torch.int32, device="cuda")
    block[:, 0] = torch.tensor([3, 30], dtype=torch.int32)
    tokens = torch.zeros((2, spec), dtype=torch.int32, device="cuda")

    out = drafter._sample_block(hidden, block, tokens)

    sampler = drafter.draft_sampler
    assert [step for step, _ in sampler.steps] == list(range(spec - 1))
    weight = drafter.lm_head.weight
    w2 = drafter.markov_head.markov_w2.weight[start : start + columns]
    for k, (_, got) in enumerate(sampler.steps, start=1):
        latent = drafter.markov_head.get_prev_latent(out[:, k - 1])
        want = hidden[:, k - 1, :] @ weight.T + latent @ w2.T
        assert torch.equal(got, want)
        assert torch.equal(out[:, k], torch.argmax(got, dim=-1) + start)


def _gate_head(
    columns: int, start: int, dtype=torch.bfloat16, org_vocab_size: int = VOCAB
):
    head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    head.shard_indices = _ShardIndices(columns, start)
    head.org_vocab_size = org_vocab_size
    head.weight = torch.zeros(columns, HIDDEN, dtype=dtype)
    return head


def test_the_shard_walk_needs_raw_logits_from_a_covered_bf16_shard() -> None:
    """The shard walk stays off unless its kernel computes what gathered rows would.

    The bias joins the raw shard logits, so a processor that scales or
    softcaps them keeps gathered rows, as do a shard past the Markov rows
    and weights other than BF16.
    """
    drafter = _drafter()
    drafter.markov_head = drafter.markov_head.to(torch.bfloat16)
    drafter.lm_head = _gate_head(8, 8)
    drafter._samples_vocab_shard = False
    supports = Mock(return_value=True)
    for scale, softcap in ((2.0, None), (None, 30.0)):
        drafter.logits_processor = Mock(
            logit_scale=scale, final_logit_softcapping=softcap
        )
        assert not drafter.keep_draft_logits_vocab_sharded(supports, 8)
    drafter.logits_processor = Mock(logit_scale=None, final_logit_softcapping=None)
    assert not drafter.keep_draft_logits_vocab_sharded(supports, 0)
    drafter.lm_head = _gate_head(8, VOCAB - 4)
    assert not drafter.keep_draft_logits_vocab_sharded(supports, VOCAB - 4)
    drafter.lm_head = _gate_head(8, 8, dtype=torch.float16)
    assert not drafter.keep_draft_logits_vocab_sharded(supports, 8)
    assert not drafter._samples_vocab_shard

    head = drafter.lm_head = _gate_head(8, 8)
    assert drafter.keep_draft_logits_vocab_sharded(supports, 8)
    assert drafter._samples_vocab_shard
    drafter.logits_processor.keep_sampled_logits_vocab_sharded.assert_called_once_with(
        head, supports
    )


# --------------------------------------------------------------------------
# Sampled proposals over the block projection
# --------------------------------------------------------------------------


class _RecordingSampler:
    """Stands in for ``DraftProposalSampler``, whose request pools need a
    scheduler: records each step's logits and proposes their argmax."""

    def __init__(self) -> None:
        self.steps: list[tuple[int, torch.Tensor]] = []

    def propose(
        self,
        logits: torch.Tensor,
        *,
        step: int,
        bias: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        next_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if bias is not None:
            logits = logits + bias.to(logits.dtype)
        self.steps.append((step, logits.clone()))
        result = torch.argmax(logits, dim=-1).to(torch.int32)
        if next_embedding is not None:
            table, dest = next_embedding
            dest.copy_(table[result.clamp(0, table.shape[0] - 1)])
        return result if out is None else out.copy_(result)


def test_the_sampled_step_reads_the_hoisted_projection() -> None:
    """Each step samples the supplied projection plus its bias instead of
    projecting the hidden state again, from the positions-strided block."""
    rows, positions = 3, 5
    drafter = _replicated_head_drafter(positions)
    torch.manual_seed(11)
    hidden = torch.randn(rows, positions - 1, HIDDEN)
    # A projection unrelated to the hidden states, laid out like the real one.
    supplied = torch.randn(rows, positions - 1, VOCAB).transpose(0, 1)
    tokens = torch.zeros(rows, positions, dtype=torch.long)
    drafter._sample_block(
        hidden,
        torch.randint(0, VOCAB, (rows, positions)),
        tokens,
        block_logits=supplied,
    )

    assert len(drafter.draft_sampler.steps) == positions - 1
    for step, got in drafter.draft_sampler.steps:
        bias = drafter._make_step_bias_fn(tokens[:, step])(0, VOCAB)
        torch.testing.assert_close(got, supplied[step] + bias.to(supplied.dtype))


# --------------------------------------------------------------------------
# Greedy Markov proposals
# --------------------------------------------------------------------------


def _eighths(*shape: int, seed: int) -> torch.Tensor:
    """Draw BF16 values in {-1/8, 0, 1/8}.

    Base logits and Markov biases are then small multiples of 1/64, exact in
    BF16 in any accumulation order and of one magnitude, so both decide
    proposals.
    """
    gen = torch.Generator().manual_seed(seed)
    return (torch.randint(-1, 2, shape, generator=gen) / 8).to(torch.bfloat16)


def test_greedy_proposals_match_the_markov_step_on_a_vocab_slice() -> None:
    """Compare the chain on tokens [8, 24) with a shard-local Markov argmax."""
    spec, rows, start, width = 6, 3, 8, 16
    drafter = _replicated_head_drafter(spec)
    markov = drafter.markov_head.to(torch.bfloat16)
    markov.markov_w1.weight.data = _eighths(VOCAB, RANK, seed=1)
    markov.markov_w2.weight.data = _eighths(VOCAB, RANK, seed=2)
    weight = _eighths(width, HIDDEN, seed=3)
    hidden = _eighths(rows, spec - 1, HIDDEN, seed=4)
    block = torch.tensor([[5], [31], [-3]], dtype=torch.int32).expand(rows, spec - 1)
    base = (hidden @ weight.T).transpose(0, 1)
    logits = base.new_full((spec - 1, rows, VOCAB), -torch.inf)
    logits[:, :, start : start + width] = base
    actual = torch.full((rows, spec), -1, dtype=torch.int32)
    drafter._sample_block(hidden, block, actual, block_logits=logits)

    expected = torch.empty_like(actual)
    expected[:, 0] = block[:, 0].clamp_min(0)
    projection = markov.markov_w2.weight[start : start + width]
    for step in range(spec - 1):
        latent = markov.markov_w1.weight[expected[:, step].long()]
        bias = (latent.float() @ projection.float().T).to(base.dtype)
        expected[:, step + 1] = (base[step] + bias).argmax(-1) + start
    assert actual[:, 0].tolist() == [5, 31, 0]
    assert ((actual[:, 1:] >= start) & (actual[:, 1:] < start + width)).all()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU draft sampling")
@pytest.mark.parametrize("rows", [3, 33, 80, 160])
@torch.inference_mode()
def test_greedy_markov_chain_records_the_full_vocab_winners(rows):
    from test.runtime.block_draft_test_utils import make_greedy_block

    width, vocab = 8, 4096
    torch.manual_seed(42)
    drafter, states, slots = make_greedy_block(
        "dspark", rows, width, vocab, "cuda", point_proposals=False, vocab_shards=1
    )
    assert drafter._greedy_workspace is None
    head = drafter.markov_head
    logits = torch.zeros(width - 1, rows, vocab, device="cuda", dtype=torch.bfloat16)
    # Flat rows depend entirely on the preceding draw. Include padding and
    # an anchor beyond the Markov vocabulary to exercise both lookup bounds.
    anchors = torch.arange(rows, dtype=torch.int32, device="cuda")
    anchors[0], anchors[1] = -1, vocab + 40
    hidden = logits.new_empty(rows, width - 1, HIDDEN)
    actual = anchors.new_empty(rows, width)
    expected = torch.empty_like(actual)
    expected[:, 0] = anchors.clamp_min(0)
    for step in range(width - 1):
        prev = expected[:, step].long().clamp_max(vocab - 1)
        bias = head.markov_w1.weight[prev] @ head.markov_w2.weight.T
        expected[:, step + 1] = (logits[step] + bias).argmax(-1)
    drafter._sample_block(hidden, anchors[:, None], actual, block_logits=logits)
    assert torch.equal(actual, expected)
    assert torch.equal(states.draft_sample_ids[slots], expected[:, 1:])
    q = torch.nn.functional.one_hot(expected[:, 1:].long(), vocab).float()
    assert torch.equal(states.draft_probs[slots, :-1], q)

    # Keep every score negative and put equal winners in distinct tiles.
    head.markov_w2.weight.zero_()
    logits.fill_(-2.0)
    logits[:, :, 300] = logits[:, :, 3900] = -0.5
    drafter._sample_block(hidden, anchors[:, None], actual, block_logits=logits)
    assert (actual[:, 1:] == 300).all()
    assert not states.invalid_draft_rows(slots, actual[:, 1:]).any()


def _dp_head_drafter(*, attn_tp_size: int, logit_scale: float | None) -> DSpark:
    """Rank 0 of a two-way vocab-sharded head shared under attention DP."""
    from transformers import PretrainedConfig

    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    tp = {"tp_rank": 0, "tp_size": 2, "tp_group": (0, 1)}
    drafter = _drafter(vocab=64)
    drafter.markov_head = drafter.markov_head.to(torch.bfloat16)
    drafter.lm_head = ParallelLMHead(
        64, HIDDEN, params_dtype=torch.bfloat16, padding_size=1, **tp
    )
    drafter.logits_processor = LogitsProcessor(
        PretrainedConfig(vocab_size=64),
        skip_all_gather=True,
        logit_scale=logit_scale,
        dp_lm_head_tp=True,
        attn_tp_size=attn_tp_size,
        **tp,
    )
    drafter._shares_dp_head = True
    return drafter


def test_point_proposals_need_the_tiled_draw_over_a_gathered_head(monkeypatch) -> None:
    """The greedy walk replaces the tiled sampler's greedy draw only, and on a
    DP-shared head only where the shard walk takes it: a head within one
    attention TP group whose shards tile the vocabulary."""
    drafter = _drafter()
    monkeypatch.setitem(global_server_args_dict, "numerics", "fast")
    assert drafter.supports_point_proposals()
    within = _dp_head_drafter(attn_tp_size=2, logit_scale=None)
    assert within.logits_processor.head_rows_replicated
    assert within.supports_point_proposals()
    spanning = _dp_head_drafter(attn_tp_size=1, logit_scale=None)
    assert not spanning.logits_processor.head_rows_replicated
    assert not spanning.supports_point_proposals()
    scaled = _dp_head_drafter(attn_tp_size=2, logit_scale=2.0)
    assert scaled.logits_processor.head_rows_replicated
    assert not scaled.supports_point_proposals()
    monkeypatch.setitem(
        global_server_args_dict, "numerics", next(iter(BITWISE_ENVELOPES))
    )
    assert not drafter.supports_point_proposals()
    assert not within.supports_point_proposals()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU draft sampling")
@pytest.mark.parametrize("rows", [3, 33, 80])
@torch.inference_mode()
def test_point_proposals_draw_the_dense_samplers_tokens(rows):
    """Point proposals keep no q and draw the dense sampler's greedy tokens at every width."""
    from test.runtime.block_draft_test_utils import make_greedy_block

    width, vocab = 8, 4096
    torch.manual_seed(7)
    dense, _, _ = make_greedy_block(
        "dspark", rows, width, vocab, "cuda", point_proposals=False, vocab_shards=1
    )
    point, states, _ = make_greedy_block(
        "dspark", rows, width, vocab, "cuda", point_proposals=True, vocab_shards=1
    )
    point.markov_head.load_state_dict(dense.markov_head.state_dict())
    assert states.draft_probs is None and point._greedy_workspace is not None
    # A softcapped vocab-parallel head fails the shard gate: the same walk runs.
    gathered = _sharded_point_drafter(
        device="cuda",
        rows=rows,
        width=width,
        vocab=vocab,
        markov_rows=vocab,
        softcap=30.0,
    )
    assert gathered._greedy_keys is None
    gathered.markov_head = point.markov_head
    logits = torch.randn(width - 1, rows, vocab, device="cuda", dtype=torch.bfloat16)
    # Equal winners in two tiles, and rows without a finite logit.
    logits[:, 0] = -2.0
    logits[:, 0, 300] = logits[:, 0, 3900] = 6.0
    logits[2, 1] = torch.nan
    logits[3, 2] = -torch.inf
    anchors = torch.arange(rows, dtype=torch.int32, device="cuda")
    anchors[0], anchors[1] = -1, vocab + 40
    hidden = logits.new_empty(rows, width - 1, HIDDEN)
    expected = anchors.new_empty(rows, width)
    actual = anchors.new_empty(rows, width)
    for count in (rows, 1, 2, rows):
        expected.fill_(-1)
        actual.fill_(-1)
        dense._sample_block(
            hidden[:count],
            anchors[:count, None],
            expected[:count],
            block_logits=logits[:, :count],
        )
        for drafter in (point, gathered):
            actual.fill_(-1)
            drafter._sample_block(
                hidden[:count],
                anchors[:count, None],
                actual[:count],
                block_logits=logits[:, :count],
            )
            assert torch.equal(actual, expected)
    assert not point._greedy_workspace.keys.view(torch.int64).any()
    assert not point._greedy_workspace.arrivals.any()


def _sharded_point_drafter(
    *,
    device: str = "cpu",
    rows: int = 3,
    width: int = 8,
    tp_size: int = 2,
    vocab: int = 64,
    added: int = 0,
    padding: int = 1,
    markov_rows: int = 64,
    head_dtype: torch.dtype = torch.bfloat16,
    logit_scale: float | None = None,
    softcap: float | None = None,
    processor: str = "base",
    tp_rank: int = 0,
) -> DSpark:
    """One rank of a vocab-parallel head, bound for greedy point proposals.

    ``processor`` builds the base processor or a model's own: ``ergo`` projects
    FP32 logits, ``beam`` and ``inkling2`` cap the gathered logits by ``softcap``.
    """
    from test.runtime.block_draft_test_utils import bind_greedy_block

    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.models.beam import BeamLogitsProcessor
    from tokenspeed.runtime.models.ergo import ErgoLogitsProcessor
    from tokenspeed.runtime.models.inkling2 import Inkling2LogitsProcessor

    tp = {"tp_rank": tp_rank, "tp_size": tp_size, "tp_group": tuple(range(tp_size))}
    drafter = _drafter(vocab=markov_rows)
    drafter.markov_head = drafter.markov_head.to(torch.bfloat16)
    drafter.lm_head = ParallelLMHead(
        vocab + added,
        HIDDEN,
        params_dtype=head_dtype,
        org_num_embeddings=vocab,
        padding_size=padding,
        **tp,
    )
    config = PretrainedConfig(vocab_size=vocab, final_logit_softcapping=softcap)
    mapping = Mapping(rank=tp_rank, world_size=tp_size, attn_tp_size=tp_size)
    drafter.logits_processor = {
        "base": lambda: LogitsProcessor(
            config,
            logit_scale=logit_scale,
            dp_lm_head_tp=False,
            attn_tp_size=tp_size,
            **tp,
        ),
        "ergo": lambda: ErgoLogitsProcessor(
            config, dp_lm_head_tp=False, attn_tp_size=tp_size, **tp
        ),
        "beam": lambda: BeamLogitsProcessor(config, mapping),
        "inkling2": lambda: Inkling2LogitsProcessor(config, mapping),
    }[processor]()
    bind_greedy_block(
        drafter,
        rows,
        width,
        vocab,
        device,
        point_proposals=True,
        shares_dp_head=False,
    )
    return drafter


@pytest.mark.parametrize(
    "variant",
    [
        {"tp_size": 1},
        {"logit_scale": 2.0},
        {"softcap": 30.0},
        {"padding": 48},
        {"added": 4},
        {"added": 1, "padding": 64},
        {"vocab": 63, "padding": 64},
        {"markov_rows": 60},
        {"head_dtype": torch.float16},
        {"processor": "beam", "softcap": 30.0},
        {"processor": "inkling2", "softcap": 30.0},
    ],
)
def test_point_walk_keeps_gathered_rows_unless_the_shards_tile_the_vocab(variant):
    """Shards that tile the vocabulary keep the walk on each rank's shard, an
    FP32 projection and uncapped model processors included. A single rank, a
    scaled or capped head (the cap after the gather too), padded or added
    rows (including sparse added tokens owned by only one rank), a Markov head
    short of the vocabulary and other weights keep the gathered walk on every
    TP rank."""
    for processor in ("ergo", "beam", "inkling2"):
        for rank in (0, 1):
            assert (
                _sharded_point_drafter(processor=processor, tp_rank=rank)._greedy_keys
                is not None
            )
    sharded = _sharded_point_drafter()
    assert sharded._greedy_workspace is not None
    # Odd rows send a spare key: the one-hop exchange moves 16-byte units.
    assert tuple(sharded._greedy_keys.shape) == (4,)
    assert tuple(sharded._greedy_gathered_keys.shape) == (8,)
    tp_size = variant.get("tp_size", 2)
    for rank in range(tp_size):
        gathered = _sharded_point_drafter(tp_rank=rank, **variant)
        assert gathered._greedy_workspace is not None
        assert gathered._greedy_keys is None and gathered._greedy_gathered_keys is None


def test_sampled_dspark_declines_vocab_sharding_uniformly_on_partial_markov_coverage():
    """Partial Markov coverage must disable sampled vocab sharding on every TP rank."""
    supports = lambda _dtype, _full, _width: True  # noqa: E731
    for rank in (0, 1):
        drafter = _sharded_point_drafter(
            vocab=64, markov_rows=48, tp_size=2, tp_rank=rank
        )
        vocab_start = int(drafter.lm_head.shard_indices.org_vocab_start_index)
        assert not drafter.keep_draft_logits_vocab_sharded(supports, vocab_start)
        assert not drafter._samples_vocab_shard
