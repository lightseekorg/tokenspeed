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
from tokenspeed_kernel.ops.sampling.cute_dsl import MarkovArgmaxWorkspace

from tokenspeed.runtime.execution.drafter import dspark as dspark_module
from tokenspeed.runtime.execution.drafter.dspark import DSpark
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.models.dspark import VanillaMarkov

VOCAB = 32
RANK = 4
HIDDEN = 6


def _drafter(spec_num_tokens: int = 8, vocab: int = VOCAB) -> DSpark:
    """A DSpark drafter shell carrying only the proposal state."""
    drafter = DSpark.__new__(DSpark)
    drafter._shares_dp_head = False
    drafter._head_max_bs = 16
    drafter.spec_num_tokens = spec_num_tokens
    drafter.lm_head = None
    drafter.draft_sampler = None  # the greedy walk
    drafter._samples_vocab_shard = False
    # Resolved without the fused step: the default walk is the unfused one.
    drafter._markov_argmax_resolved = True
    drafter._markov_argmax_workspace = None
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
    """The anchor is the target's last output and each step's input is a
    vocab-parallel argmax; both can be out of range before the loop's own
    clamp runs, and the Markov head embeds them.
    """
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


def _install_recording_argmax(drafter: DSpark, lm_head_weight: torch.Tensor) -> list:
    """Replace the vocab-parallel argmax with a recording torch reference."""
    seen: list[tuple[int, torch.Tensor]] = []
    drafter.lm_head = _ShardedHead(lm_head_weight)

    def fake_argmax(hidden, out=None, bias_fn=None, *, base_logits):
        logits = base_logits.float()
        if bias_fn is not None:
            logits = logits + bias_fn(0, logits.shape[-1]).float()
        argmax = torch.argmax(logits, dim=-1)
        seen.append((len(seen), argmax.clone()))
        if out is not None:
            out.copy_(argmax.view_as(out))
            return out
        return argmax

    drafter._greedy_argmax_vocab_parallel = fake_argmax
    return seen


def test_anchor_is_copied_and_drafts_fill_the_rest_of_the_block() -> None:
    spec = 8
    drafter = _drafter(spec_num_tokens=spec)
    torch.manual_seed(1)
    lm_head = torch.randn(VOCAB, HIDDEN)
    _install_recording_argmax(drafter, lm_head)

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

    _install_recording_argmax(drafter, lm_head)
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
        _install_recording_argmax(drafter, lm_head)
        block_ids = torch.zeros((1, spec - 1), dtype=torch.int32)
        block_ids[0, 0] = anchor
        next_tokens = torch.zeros((1, spec), dtype=torch.int32)
        proposals.append(
            drafter._sample_block(draft_hidden, block_ids, next_tokens).clone()
        )

    assert proposals[0][0, 1:].tolist() != proposals[1][0, 1:].tolist()


def test_proposals_are_valid_token_ids() -> None:
    """clamp_(min=0) guards the vocab-parallel all-shards-lost case."""
    spec = 6
    drafter = _drafter(spec_num_tokens=spec)
    _install_recording_argmax(drafter, torch.randn(VOCAB, HIDDEN))
    out = drafter._sample_block(
        torch.randn(1, spec - 1, HIDDEN),
        torch.zeros((1, spec - 1), dtype=torch.int32),
        torch.zeros((1, spec), dtype=torch.int32),
    )
    assert int(out.min()) >= 0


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
    drafter.lm_head = _ShardedHead(weight)
    received: list[torch.Tensor] = []

    def fake_argmax(hidden, out=None, bias_fn=None, base_logits=None):
        assert base_logits is not None, "the walk must use the hoisted slice"
        assert base_logits.is_contiguous()
        received.append(base_logits.clone())
        logits = base_logits.float()
        if bias_fn is not None:
            logits = logits + bias_fn(0, logits.shape[-1]).float()
        argmax = torch.argmax(logits, dim=-1)
        if out is not None:
            out.copy_(argmax.view_as(out))
            return out
        return argmax

    drafter._greedy_argmax_vocab_parallel = fake_argmax
    hidden = torch.randn(3, drafter.spec_num_tokens, HIDDEN)
    ids = torch.zeros(3, drafter.spec_num_tokens, dtype=torch.long)
    block = torch.randint(0, VOCAB, (3, drafter.spec_num_tokens))
    drafter._sample_block(hidden, block, ids)

    assert len(received) == drafter.spec_num_tokens - 1
    for k, got in enumerate(received, start=1):
        want = hidden[:, k - 1, :].to(weight.dtype) @ weight.T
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


@pytest.mark.skipif(
    not torch.cuda.is_available() or not dspark_module.current_platform().is_cdna5,
    reason="the decode GEMV block projection is CDNA5's",
)
@pytest.mark.parametrize("rows, positions", [(1, 8), (2, 8)])
def test_cdna5_projects_decode_blocks_on_the_decode_gemv(rows, positions) -> None:
    """Up to 16 rows the block projection is the decode GEMV's, close to the
    FP32 product; every position still takes its own rows."""
    hidden, vocab = 7168, 2048
    drafter = _drafter(spec_num_tokens=positions, vocab=vocab)
    torch.manual_seed(3)
    weight = (torch.randn(vocab + 16, hidden, device="cuda") * 0.02).to(torch.bfloat16)
    drafter.lm_head = _ShardedHead(weight[:vocab], org_vocab_size=vocab)
    draft_hidden = torch.randn(
        rows, positions, hidden, device="cuda", dtype=torch.bfloat16
    )

    block = drafter._block_base_logits(draft_hidden, full_vocab=False)

    flat = draft_hidden.reshape(rows * positions, hidden)
    gemv = dspark_module.mm(flat, weight[:vocab])
    assert torch.equal(block, gemv.view(rows, positions, vocab).transpose(0, 1))
    reference = flat.float() @ weight[:vocab].float().T
    torch.testing.assert_close(
        block.transpose(0, 1).reshape(rows * positions, vocab).float(),
        reference,
        atol=0.05,
        rtol=0.02,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not dspark_module.current_platform().is_cdna5,
    reason="the K3 LM-head tile block projection is CDNA5's",
)
@pytest.mark.parametrize("rows, positions", [(8, 7), (12, 5)])
def test_cdna5_projects_k3_decode_blocks_on_the_lm_head_tiles(rows, positions) -> None:
    """From 17 to 64 rows (K3.1's C8, C16 and C24 blocks) a K3 TP8 vocab
    shard's block projection is the target's LM-head GEMM, close to the FP32
    product; every position still takes its own rows."""
    lm_head_tiles = pytest.importorskip(
        "tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.lm_head"
    )
    vocab, hidden = lm_head_tiles.K3_LM_HEAD_SHAPE
    drafter = _drafter(spec_num_tokens=positions, vocab=vocab)
    torch.manual_seed(5)
    weight = (torch.randn(vocab, hidden, device="cuda") * 0.02).to(torch.bfloat16)
    drafter.lm_head = _ShardedHead(weight, org_vocab_size=vocab)
    draft_hidden = torch.randn(
        rows, positions, hidden, device="cuda", dtype=torch.bfloat16
    )

    block = drafter._block_base_logits(draft_hidden, full_vocab=False)

    flat = draft_hidden.reshape(rows * positions, hidden)
    tiles = lm_head_tiles.gluon_lm_head_gfx1250(flat, weight)
    assert torch.equal(block, tiles.view(rows, positions, vocab).transpose(0, 1))
    reference = flat.float() @ weight.float().T
    torch.testing.assert_close(
        block.transpose(0, 1).reshape(rows * positions, vocab).float(),
        reference,
        atol=0.05,
        rtol=0.02,
    )


def test_the_block_projection_keeps_an_empty_vocab_shard() -> None:
    drafter = _drafter(spec_num_tokens=4)
    drafter.lm_head = _ShardedHead(torch.randn(0, HIDDEN))
    logits = drafter._block_base_logits(torch.randn(2, 3, HIDDEN), full_vocab=False)
    torch.testing.assert_close(logits, torch.empty(3, 2, 0))


def _replicated_head_drafter(positions: int) -> DSpark:
    """Attention DP without LM-head TP: the target's head is replicated."""
    from tokenspeed.runtime.layers.linear import ReplicatedLinear
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor

    drafter = _drafter(spec_num_tokens=positions)
    head = ReplicatedLinear(
        HIDDEN, VOCAB, bias=False, quant_config=None, prefix="lm_head"
    )
    torch.manual_seed(5)
    head.weight.data.copy_(torch.randn(VOCAB, HIDDEN))
    drafter.lm_head = head
    drafter.logits_processor = LogitsProcessor(
        SimpleNamespace(model_type="test", vocab_size=VOCAB),
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    drafter._dist_argmax_state = None
    return drafter


def test_a_replicated_head_step_takes_the_hoisted_projection() -> None:
    """The step adds the bias to the supplied projection instead of projecting
    the hidden state again, and reads it in the block's positions-strided
    layout."""
    rows, positions = 3, 4
    drafter = _replicated_head_drafter(positions)
    torch.manual_seed(11)
    hidden = torch.randn(rows, HIDDEN)
    projected = drafter._greedy_argmax_vocab_parallel(hidden).long()
    # A supplied projection whose winner differs from the hidden state's own.
    target = (projected + 1) % VOCAB
    block = torch.full((rows, positions, VOCAB), -1.0).transpose(0, 1)
    block[1, torch.arange(rows), target] = 1.0
    assert not block[1].is_contiguous()

    got = drafter._greedy_argmax_vocab_parallel(hidden, base_logits=block[1])

    assert torch.equal(got.long(), target)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused walk is CUDA-only")
def test_a_replicated_head_does_not_take_distributed_greedy_kernels() -> None:
    drafter = _replicated_head_drafter(positions=6)
    drafter._markov_argmax_resolved = False
    block_logits = torch.zeros(5, 4, VOCAB, dtype=torch.bfloat16, device="cuda")
    assert not drafter._fused_walk_fits(block_logits)
    assert drafter._resolve_markov_argmax(block_logits) is None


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


def _gate_head(columns: int, start: int, dtype=torch.bfloat16):
    head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    head.shard_indices = _ShardIndices(columns, start)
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
    drafter.draft_sampler = _RecordingSampler()
    torch.manual_seed(11)
    hidden = torch.randn(rows, positions - 1, HIDDEN)
    # A projection unrelated to the hidden states, laid out like the real one.
    supplied = torch.randn(rows, positions - 1, VOCAB).transpose(0, 1)
    drafter._block_base_logits = lambda draft_hidden, *, full_vocab: supplied
    tokens = torch.zeros(rows, positions, dtype=torch.long)
    drafter._sample_block(hidden, torch.randint(0, VOCAB, (rows, positions)), tokens)

    assert len(drafter.draft_sampler.steps) == positions - 1
    for step, got in drafter.draft_sampler.steps:
        bias = drafter._make_step_bias_fn(tokens[:, step])(0, VOCAB)
        torch.testing.assert_close(got, supplied[step] + bias.to(supplied.dtype))


# --------------------------------------------------------------------------
# The fused step
# --------------------------------------------------------------------------


def _eighths(*shape: int, seed: int) -> torch.Tensor:
    """Draw BF16 values in {-1/8, 0, 1/8}.

    Base logits and Markov biases are then small multiples of 1/64, exact in
    BF16 in any accumulation order and of one magnitude, so both decide
    proposals.
    """
    gen = torch.Generator().manual_seed(seed)
    return (torch.randint(-1, 2, shape, generator=gen) / 8).to(torch.bfloat16)


def _kernel_contract(workspace, base, prev, embedding, projection, start, out):
    """markov_argmax_step on one rank, written in torch: the kernel needs a GPU.

    Clamp the previous token, round the FP32 bias to the logits dtype, add in
    that dtype and write the global id of the argmax.
    """
    assert workspace.vocab_per_rank == base.shape[-1] == projection.shape[0]
    latent = embedding[prev.long().clamp(0, embedding.shape[0] - 1)]
    bias = (latent.float() @ projection.float().T).to(base.dtype)
    out.copy_(torch.argmax((base + bias).float(), dim=-1) + start)


def _shard_walk(fused: bool, monkeypatch) -> torch.Tensor:
    """Walk a rank whose head shard is tokens [8, 24) of the 32-token vocab."""
    spec, rows, start, width = 6, 3, 8, 16
    drafter = _drafter(spec_num_tokens=spec)
    markov = drafter.markov_head.to(torch.bfloat16)
    markov.markov_w1.weight.data = _eighths(VOCAB, RANK, seed=1)
    markov.markov_w2.weight.data = _eighths(VOCAB, RANK, seed=2)
    drafter.lm_head = _ShardedHead(_eighths(width, HIDDEN, seed=3), start=start)
    hidden = _eighths(rows, spec, HIDDEN, seed=4)
    block_ids = torch.tensor([[5], [31], [-3]], dtype=torch.int32).expand(
        rows, spec - 1
    )
    next_tokens = torch.full((rows, spec), -1, dtype=torch.int32)

    def unfused_argmax(hidden, out=None, bias_fn=None, base_logits=None):
        assert not fused, "the fused walk must not run the unfused step"
        assert hidden.shape[0] == base_logits.shape[0] == rows
        bias = bias_fn(start, base_logits.shape[-1]).to(base_logits.dtype)
        out.copy_(torch.argmax((base_logits + bias).float(), dim=-1) + start)
        return out

    drafter._greedy_argmax_vocab_parallel = unfused_argmax
    if fused:
        drafter._markov_argmax_workspace = MarkovArgmaxWorkspace(
            state=None,
            device=torch.device("cpu"),
            max_rows=rows,
            vocab_per_rank=width,
            rank_dim=RANK,
            dtype=torch.bfloat16,
            keys=torch.empty(0, dtype=torch.int64),
            ctas_done=torch.empty(0, dtype=torch.int32),
            kernels={},
        )
        monkeypatch.setattr(dspark_module, "markov_argmax_step", _kernel_contract)
    return drafter._sample_block(hidden, block_ids, next_tokens).clone()


def test_the_fused_walk_proposes_what_the_unfused_walk_does(monkeypatch) -> None:
    """The fused walk proposes exactly what the unfused walk does.

    Each fused position must read its own base logits, the token just written
    for the previous position (clamped), this rank's projection rows, and its
    vocabulary offset.
    """
    unfused = _shard_walk(False, monkeypatch)
    fused = _shard_walk(True, monkeypatch)
    assert unfused[:, 0].tolist() == [5, 31, 0]
    assert ((unfused[:, 1:] >= 8) & (unfused[:, 1:] < 24)).all()
    assert torch.equal(fused, unfused)


def _gate_drafter(markov_dtype, markov_vocab: int, state) -> DSpark:
    drafter = _drafter()
    drafter._markov_argmax_resolved = False
    drafter.markov_head = VanillaMarkov(vocab_size=markov_vocab, markov_rank=128).to(
        markov_dtype
    )
    drafter.lm_head = _ShardedHead(
        torch.zeros(16, HIDDEN, dtype=torch.bfloat16), start=16, org_vocab_size=32
    )
    drafter._dist_argmax_state = state
    drafter.input_buffers = InputBuffers(
        max_bs=12, max_num_tokens=96, state_write_padding_pool_index=0, device="cpu"
    )
    return drafter


@pytest.mark.parametrize(
    "markov_dtype, markov_vocab, has_state, fused",
    [
        (torch.bfloat16, 32, True, True),
        (torch.bfloat16, 32, False, False),  # no distributed-argmax slots
        (torch.float32, 32, True, False),  # Markov head in another dtype
        (torch.bfloat16, 24, True, False),  # a shard without Markov rows
    ],
)
def test_the_fused_step_resolves_once_where_the_distributed_argmax_runs(
    monkeypatch, markov_dtype, markov_vocab, has_state, fused
) -> None:
    created = []

    def create(state, **kwargs):
        created.append((state, kwargs))
        return "workspace"

    monkeypatch.setattr(dspark_module, "create_markov_argmax_workspace", create)
    state = object() if has_state else None
    drafter = _gate_drafter(markov_dtype, markov_vocab, state)
    block_logits = torch.zeros(3, 16, dtype=torch.bfloat16)

    for _ in range(2):
        got = drafter._resolve_markov_argmax(block_logits)
        assert got == ("workspace" if fused else None)
    assert drafter._markov_argmax_resolved
    if fused:
        assert created == [
            (
                state,
                dict(
                    device=block_logits.device,
                    max_rows=12,
                    vocab_per_rank=16,
                    rank_dim=128,
                    dtype=torch.bfloat16,
                ),
            )
        ]
    else:
        assert created == []


def test_the_fused_step_is_never_resolved_inside_a_capture(monkeypatch) -> None:
    """A first walk inside a capture keeps the unfused step for now.

    Allocation and compilation belong to warmup, so the verdict waits for an
    eager walk.
    """
    monkeypatch.setattr(
        dspark_module, "is_current_stream_capturing", lambda device: True
    )
    monkeypatch.setattr(
        dspark_module,
        "create_markov_argmax_workspace",
        lambda *a, **k: pytest.fail("created inside a capture"),
    )
    drafter = _gate_drafter(torch.bfloat16, 32, object())
    assert drafter._resolve_markov_argmax(torch.zeros(3, 16)) is None
    assert not drafter._markov_argmax_resolved


def test_cpu_markov_fallback_does_not_query_cuda_capture(monkeypatch) -> None:
    """The non-CUDA fallback must work without CUDA runtime bindings."""

    def unavailable_cuda():
        pytest.fail("CPU Markov fallback queried the CUDA capture state")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", unavailable_cuda)
    drafter = _gate_drafter(torch.bfloat16, 32, None)
    assert drafter._resolve_markov_argmax(torch.zeros(3, 16)) is None
    assert drafter._markov_argmax_resolved
