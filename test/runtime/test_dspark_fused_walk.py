"""DSpark's greedy walk as one launch and one exchange per round.

The fused round must reproduce the generic walk token for token: the bias is
the BF16 Markov GEMM, the logit is the BF16 sum, and the winner is the first
maximum over the global vocabulary, which across shards means the lowest
token id among equal logits. Ranks are simulated on one device by running
each shard's round and concatenating the words as the all-gather would, or
taking their maximum as an all-reduce MAX would.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.execution.drafter._dspark_walk import (
    dspark_walk_finish,
    dspark_walk_round,
)
from tokenspeed.runtime.execution.drafter.dspark import DSpark
from tokenspeed.runtime.models.dspark import VanillaMarkov

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused walk is a GPU kernel"
)

RANK = 512
HIDDEN = 64


def _reference_walk(base, latent_table, bias_weight, anchor, shards):
    """The generic walk: BF16 bias GEMM, BF16 sum, per-shard first max, then
    the first rank holding the largest maximum."""
    positions, rows, vocab = base.shape
    width = vocab // shards
    tokens = torch.empty((rows, positions + 1), dtype=torch.int32, device=base.device)
    tokens[:, 0] = anchor
    for k in range(1, positions + 1):
        prev = tokens[:, k - 1].long().clamp(0, latent_table.shape[0] - 1)
        bias = torch.matmul(latent_table[prev], bias_weight.T)
        logits = base[k - 1] + bias
        best, ids = torch.max(logits.view(rows, shards, width), dim=-1)
        ids = ids + torch.arange(shards, device=base.device) * width
        rank = torch.argmax(best, dim=-1, keepdim=True)
        tokens[:, k] = torch.gather(ids, 1, rank).view(-1).to(torch.int32)
    return tokens


def _fused_walk(base, latent_table, bias_weight, anchor, shards, reduce_max=False):
    """Every simulated rank runs its shard; all must agree on the block.

    The words are exchanged gathered, or reduced with MAX to one per row.
    """
    positions, rows, vocab = base.shape
    width = vocab // shards
    device = base.device
    decoded = 1 if reduce_max else shards
    tokens = [
        torch.zeros((rows, positions + 1), dtype=torch.int32, device=device)
        for _ in range(shards)
    ]
    for t in range(shards):
        tokens[t][:, 0] = anchor
    gathered = None
    for k in range(1, positions + 1):
        words = []
        for t in range(shards):
            word = torch.zeros(rows, dtype=torch.int64, device=device)
            dspark_walk_round(
                base[k - 1, :, t * width : (t + 1) * width],
                latent_table,
                bias_weight[t * width : (t + 1) * width],
                tokens[t],
                word,
                gathered,
                column=k,
                vocab_start=t * width,
                tp=decoded,
            )
            words.append(word)
        gathered = torch.stack(words).amax(0) if reduce_max else torch.cat(words)
    for t in range(shards):
        dspark_walk_finish(tokens[t], gathered, column=positions, tp=decoded)
    for t in range(1, shards):
        torch.testing.assert_close(tokens[t], tokens[0], rtol=0, atol=0)
    return tokens[0]


def _weights(vocab, seed, scale=0.05):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    latent_table = torch.randn(
        (vocab, RANK), generator=gen, device="cuda", dtype=torch.bfloat16
    )
    bias_weight = (
        torch.randn((vocab, RANK), generator=gen, device="cuda", dtype=torch.bfloat16)
        * scale
    )
    return latent_table, bias_weight, gen


@pytest.mark.parametrize("reduce_max", [False, True])
@pytest.mark.parametrize("rows", [3, 33, 80, 160])
@pytest.mark.parametrize("shards", [1, 4])
def test_the_fused_walk_matches_the_generic_walk(rows, shards, reduce_max) -> None:
    vocab, positions = 4096, 7
    latent_table, bias_weight, gen = _weights(vocab, seed=rows * 10 + shards)
    base = (
        torch.randn(
            (positions, rows, vocab), generator=gen, device="cuda", dtype=torch.bfloat16
        )
        * 4
    )
    anchor = torch.randint(
        0, vocab, (rows,), generator=gen, device="cuda", dtype=torch.int32
    )

    expected = _reference_walk(base, latent_table, bias_weight, anchor, shards)
    produced = _fused_walk(base, latent_table, bias_weight, anchor, shards, reduce_max)
    assert produced.tolist() == expected.tolist()


def test_the_walk_reads_rows_beyond_int32_offsets() -> None:
    vocab, rows = 64, 3
    latent_table, bias_weight, gen = _weights(vocab, seed=71)
    row_stride = 2**30 + 64
    base = torch.empty_strided(
        (1, rows, vocab),
        (rows * row_stride, row_stride, 1),
        dtype=torch.bfloat16,
        device="cuda",
    )
    base.copy_(torch.randn((1, rows, vocab), generator=gen, device="cuda"))
    anchor = torch.arange(rows, device="cuda", dtype=torch.int32)
    expected = _reference_walk(base, latent_table, bias_weight, anchor, 1)
    produced = _fused_walk(base, latent_table, bias_weight, anchor, 1)
    torch.testing.assert_close(produced, expected, rtol=0, atol=0)


def test_a_strong_bias_carries_the_chain() -> None:
    """With the base logits flat, every proposal is the previous token's
    bigram winner, so a wrong previous token derails the whole block."""
    vocab, positions, rows = 1024, 7, 4
    latent_table, bias_weight, gen = _weights(vocab, seed=7, scale=1.0)
    base = torch.zeros((positions, rows, vocab), device="cuda", dtype=torch.bfloat16)
    anchor = torch.tensor([0, 5, 77, 1023], device="cuda", dtype=torch.int32)

    expected = _reference_walk(base, latent_table, bias_weight, anchor, 4)
    produced = _fused_walk(base, latent_table, bias_weight, anchor, 4)
    assert produced.tolist() == expected.tolist()
    assert len({tuple(row) for row in produced[:, 1:].tolist()}) > 1


def test_ties_go_to_the_lowest_token_id_across_shards() -> None:
    vocab, positions, rows = 1024, 2, 2
    latent_table, bias_weight, _ = _weights(vocab, seed=3)
    bias_weight.zero_()
    base = torch.full(
        (positions, rows, vocab), -3.0, device="cuda", dtype=torch.bfloat16
    )
    # Row 0: equal maxima in shard 3 and shard 1; row 1: twice inside shard 2.
    base[:, 0, 900] = 2.0
    base[:, 0, 300] = 2.0
    base[:, 1, 700] = 1.5
    base[:, 1, 520] = 1.5
    anchor = torch.zeros(rows, device="cuda", dtype=torch.int32)

    for reduce_max in (False, True):
        produced = _fused_walk(base, latent_table, bias_weight, anchor, 4, reduce_max)
        assert produced[:, 1:].tolist() == [[300, 300], [520, 520]]


def test_negative_logits_order_by_value_not_by_bits() -> None:
    """Negative BF16 values grow in bit pattern as they fall; the packed key
    must still rank -0.5 above -2.0."""
    vocab, positions, rows = 1024, 1, 1
    latent_table, bias_weight, _ = _weights(vocab, seed=5)
    bias_weight.zero_()
    base = torch.full(
        (positions, rows, vocab), -2.0, device="cuda", dtype=torch.bfloat16
    )
    base[0, 0, 811] = -0.5
    base[0, 0, 12] = -7.0
    anchor = torch.zeros(rows, device="cuda", dtype=torch.int32)

    produced = _fused_walk(base, latent_table, bias_weight, anchor, 4)
    assert produced[0, 1].item() == 811


def test_out_of_range_anchors_read_the_boundary_rows() -> None:
    vocab, positions, rows = 1024, 3, 3
    latent_table, bias_weight, gen = _weights(vocab, seed=9, scale=1.0)
    base = torch.zeros((positions, rows, vocab), device="cuda", dtype=torch.bfloat16)
    wild = torch.tensor([-5, vocab + 40, 2**30], device="cuda", dtype=torch.int32)
    clamped = wild.clamp(0, vocab - 1)

    produced = _fused_walk(base, latent_table, bias_weight, wild, 4)
    expected = _fused_walk(base, latent_table, bias_weight, clamped, 4)
    assert produced[:, 1:].tolist() == expected[:, 1:].tolist()


@torch.inference_mode()
def test_greedy_proposals_record_the_fused_walk_winners() -> None:
    from test.runtime.block_draft_test_utils import bind_greedy_block

    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor

    rows, vocab, width = 5, 2048, 8
    torch.manual_seed(0)
    drafter = DSpark.__new__(DSpark)
    drafter.markov_head = VanillaMarkov(vocab_size=vocab, markov_rank=RANK).to(
        device="cuda", dtype=torch.bfloat16
    )
    drafter.logits_processor = LogitsProcessor(
        SimpleNamespace(vocab_size=vocab), dp_lm_head_tp=False, attn_tp_size=1
    )
    drafter._samples_vocab_shard = False
    states, slots = bind_greedy_block(drafter, rows, width, vocab, "cuda")
    gen = torch.Generator(device="cuda").manual_seed(rows)
    hidden = torch.randn(
        (rows, width - 1, HIDDEN), generator=gen, device="cuda", dtype=torch.bfloat16
    )
    block = torch.randint(
        vocab, (rows, width - 1), generator=gen, device="cuda", dtype=torch.int32
    )
    weights = torch.randn(vocab, HIDDEN, device="cuda", dtype=torch.bfloat16)
    logits = (hidden @ weights.T).transpose(0, 1).contiguous()
    embedding = drafter.markov_head.markov_w1.weight
    projection = drafter.markov_head.markov_w2.weight
    expected = _reference_walk(logits, embedding, projection, block[:, 0], 1)
    fused = _fused_walk(logits, embedding, projection, block[:, 0], 1)
    assert torch.equal(fused, expected)
    actual = torch.full_like(expected, -1)
    drafter._sample_block(hidden, block, actual, block_logits=logits)
    assert torch.equal(actual, expected)
    assert not states.invalid_draft_rows(slots, actual[:, 1:]).any()
    q = torch.nn.functional.one_hot(expected[:, 1:].long(), vocab).float()
    assert torch.equal(states.draft_probs[slots, :-1], q)
