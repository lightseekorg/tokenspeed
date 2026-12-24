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

"""The greedy sampler on vocab-sharded logits follows the ``argmax`` contract.

Each of eight simulated ranks holds its raw LM-head shard. The sampler takes
the best token of its shard (logit scale, softcap and grammar mask fused) and
gathers one candidate per rank. Its tokens must be those that ``argmax``
documents for the whole rows: the lowest id among equal logits, inside a shard
and across shards, NaNs skipped, and -1 for a row of only NaNs.

The expected ids are computed here by definition, not by the whole-row kernel:
``cute_dsl_argmax`` may pick another of several tied ids, and returns 0 for a
row without a number above -inf. The sampler on whole rows is compared only
where a row has one finite maximum, on which every kernel agrees.

On a GPU the shard selection and the merge are the real kernels. On a CPU a
torch reference of their contract stands in, so only the sampler is tested.
"""

from __future__ import annotations

import inspect
import os
import sys
from test.runtime.sampling.proposal_fixtures import point_proposals

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=20, suite="runtime-1gpu")

from tokenspeed.runtime.grammar.base_grammar_backend import (  # noqa: E402
    get_apply_vocab_mask_func,
)
from tokenspeed.runtime.layers import sampled_vocab_shard as shard_module  # noqa: E402
from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.layers.sampled_vocab_shard import (  # noqa: E402
    SampledVocabShard,
)
from tokenspeed.runtime.sampling.backends import greedy as greedy_module  # noqa: E402
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.greedy import (  # noqa: E402
    GreedySamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch  # noqa: E402

RANKS = 8
SHARD = 2600
VOCAB = RANKS * SHARD
SCALE = 0.17677669529663687
SOFTCAP = 20.0
BS = 3
N = 8
POOL = 8

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]


def _finish(raw: torch.Tensor) -> torch.Tensor:
    """The logits processor's scale and fused softcap, rounded as it stores them."""
    x = (raw.float() * SCALE).to(raw.dtype).float() / SOFTCAP
    return ((2 * torch.sigmoid(2 * x) - 1) * SOFTCAP).to(raw.dtype)


def _allowed(mask: torch.Tensor, start: int, columns: int) -> torch.Tensor:
    token = torch.arange(start, start + columns, device=mask.device)
    return ((mask[:, token // 32] >> (token % 32)) & 1) != 0


def _reference_topk(
    logits,
    k,
    logit_scale,
    vocab_start,
    out,
    *,
    softcap,
    softcap_form,
    vocab_mask,
    values_out,
    halo_out,
    skip_nan,
) -> None:
    assert values_out is None and halo_out is None and skip_nan
    if softcap is None:
        assert (logit_scale, softcap_form) == (None, None)
        x = logits.float()
    else:
        assert (logit_scale, softcap, softcap_form) == (SCALE, SOFTCAP, "sigmoid")
        x = _finish(logits).float()
    if vocab_mask is not None:
        x = x.masked_fill(~_allowed(vocab_mask, vocab_start, x.shape[1]), float("-inf"))
    ids = (torch.arange(x.shape[1], device=x.device) + vocab_start).expand_as(x)
    _best_numbers(x, ids.float(), k, out[:, k:], out[:, :k])


def _best_numbers(values, ids, k, ids_out, values_out) -> None:
    """The ``k`` best non-NaN values, first column first among equal ones."""
    assert k == 1
    is_nan = values.isnan()
    top = values.masked_fill(is_nan, float("-inf")).max(-1, keepdim=True).values
    first = ((values == top) & ~is_nan).int().argmax(-1, keepdim=True)
    empty = is_nan.all(-1, keepdim=True)
    ids_out.copy_(ids.gather(1, first).masked_fill(empty, -1).to(ids_out.dtype))
    values_out.copy_(top.masked_fill(empty, float("nan")))


def _reference_merge(pairs, k, softcap, ids_out, values_out, skip_nan) -> None:
    assert softcap is None and skip_nan
    ranks, rows, _ = pairs.shape
    by_row = pairs.transpose(0, 1)
    values = by_row[:, :, :k].reshape(rows, ranks * k)
    ids = by_row[:, :, k:].reshape(rows, ranks * k)
    _best_numbers(values, ids, k, ids_out, values_out)


class _Group:
    """Eight ranks' raw shards; ``shard`` picks the rank that samples."""

    def __init__(self, raw: torch.Tensor, allowed: torch.Tensor | None):
        self.raw = raw
        self.rank = 0
        # Whether the model scales and softcaps its logits.
        self.capped = True
        self.mask = None
        if allowed is not None:
            bits = allowed.view(raw.shape[0], -1, 32).to(torch.int64)
            bits = (bits << torch.arange(32, device=raw.device)).sum(-1)
            self.mask = torch.where(bits >= 2**31, bits - 2**32, bits).to(torch.int32)

    def whole(self) -> LogitsProcessorOutput:
        # fp32 holds the 16-bit values exactly; xgrammar masks only fp32 on a CPU.
        logits = _finish(self.raw) if self.capped else self.raw.clone()
        return LogitsProcessorOutput(next_token_logits=logits.float())

    def targets(self) -> LogitsProcessorOutput:
        """The expected ids as the output of a fused argmax: a backend given
        them runs its verifier on the contract's targets, and no argmax."""
        return LogitsProcessorOutput(
            next_token_logits=None, next_token_ids=_targets(self).to(torch.int64)
        )

    def _gather_full(self, logits: torch.Tensor) -> torch.Tensor:
        raise AssertionError("the greedy sampler gathered whole rows")

    def shard(self, rank: int) -> LogitsProcessorOutput:
        self.rank = rank
        return LogitsProcessorOutput(
            next_token_logits=None,
            vocab_shard=SampledVocabShard(
                logits=self.raw[:, rank * SHARD : (rank + 1) * SHARD],
                columns=SHARD,
                vocab_start=rank * SHARD,
                logit_scale=SCALE if self.capped else None,
                softcap=SOFTCAP if self.capped else None,
                softcap_form="sigmoid" if self.capped else None,
                tp_size=RANKS,
                tp_group=tuple(range(RANKS)),
                gather_full=self._gather_full,
            ),
        )

    def all_gather_single(self, landing, staged, group) -> None:
        """Every rank's packed pair, rank-major: this rank's from the sampler,
        the peers' from the same selection on their shards."""
        rows, width = staged.shape
        assert width == 2
        for peer in range(RANKS):
            if peer == self.rank:
                landing[peer * rows : (peer + 1) * rows] = staged
                continue
            shard_module.vocab_shard_topk(
                self.raw[:, peer * SHARD : (peer + 1) * SHARD],
                1,
                SCALE if self.capped else None,
                peer * SHARD,
                landing[peer * rows : (peer + 1) * rows],
                softcap=SOFTCAP if self.capped else None,
                softcap_form="sigmoid" if self.capped else None,
                vocab_mask=self.mask,
                values_out=None,
                halo_out=None,
                skip_nan=True,
            )


def _raw_logits(case: str, rows: int, device: str) -> torch.Tensor:
    gen = torch.Generator().manual_seed(17)
    if case == "distinct":
        raw = torch.randn(rows, VOCAB, generator=gen) * 3
        peaks = torch.randint(0, VOCAB, (rows,), generator=gen)
        raw[torch.arange(rows), peaks] += 80
    elif case == "tied":
        # Seven levels over the whole vocabulary: thousands of equal maxima
        # in every shard.
        raw = torch.randint(-3, 4, (rows, VOCAB), generator=gen).float()
    elif case == "tied_across_shards":
        # One maximum in each of two shards; row r's lower one is in shard r % 7.
        raw = torch.randn(rows, VOCAB, generator=gen)
        for r in range(rows):
            raw[r, (r % 7) * SHARD + 2599 - r] = 90.0
            raw[r, 7 * SHARD + r] = 90.0
    else:
        assert case == "tied_by_softcap"
        # Different raw logits that the softcap rounds to one value.
        raw = torch.randn(rows, VOCAB, generator=gen)
        columns = torch.randint(0, VOCAB, (rows, 40), generator=gen)
        raw.scatter_(1, columns, 3000 + 50 * torch.rand(rows, 40, generator=gen))
    return raw.to(device, torch.bfloat16)


def _mask_rows(case: str, raw: torch.Tensor) -> torch.Tensor | None:
    """Allowed tokens per row, or None for a server without a grammar."""
    rows = raw.shape[0]
    if case == "none":
        return None
    allowed = torch.ones(rows, VOCAB, dtype=torch.bool, device=raw.device)
    if case == "all_allowed":
        return allowed
    assert case == "best_banned"
    # Bans the unmasked winner of every row and half of the other tokens; the
    # last row allows one token and the first none.
    gen = torch.Generator().manual_seed(5)
    allowed &= (torch.rand(rows, VOCAB, generator=gen) < 0.5).to(raw.device)
    winner = _finish(raw).float().argmax(-1, keepdim=True)
    allowed.scatter_(1, winner, False)
    allowed[-1] = False
    allowed[-1, 5 * SHARD + 31] = True
    allowed[0] = False
    return allowed


def _backend(device: str, **overrides) -> GreedySamplingBackend:
    fields = dict(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        max_bs=BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device=device,
        tp_group=tuple(range(RANKS)),
        # One process stands in for the group: nothing to broadcast.
        enable_tp_sync=False,
        enable_packed_verify=False,
    )
    fields.update(overrides)
    return GreedySamplingBackend(SamplingBackendConfig(**fields))


def _group(monkeypatch, device, logits, mask, rows) -> _Group:
    raw = _raw_logits(logits, rows, device)
    group = _Group(raw, _mask_rows(mask, raw))
    if device == "cpu":
        monkeypatch.setattr(shard_module, "vocab_shard_topk", _reference_topk)
        monkeypatch.setattr(shard_module, "vocab_topk_merge", _reference_merge)
    monkeypatch.setattr(shard_module, "all_gather_single", group.all_gather_single)
    return group


def _info(group: _Group) -> SamplingBatchInfo:
    return SamplingBatchInfo(
        req_pool_indices=torch.arange(BS, device=group.raw.device),
        vocab_mask=group.mask,
        apply_vocab_mask=get_apply_vocab_mask_func("xgrammar"),
        vocab_size=VOCAB,
        device=str(group.raw.device),
    )


def _verify_info(
    group: _Group, candidates: torch.Tensor, output: LogitsProcessorOutput
) -> SamplingBatchInfo:
    """The step's info with the one-hot proposals of a greedy drafter. The
    filler id VOCAB, which no target equals, is declared as the last token."""
    info = _info(group)
    if output.next_token_ids is not None:
        # The expected ids already obey the mask.
        info.vocab_mask = None
    info.draft_probs = point_proposals(
        info.req_pool_indices, candidates.clamp(max=VOCAB - 1), POOL, VOCAB
    )
    return info


def _targets(group: _Group) -> torch.Tensor:
    """Each row's greedy token by definition: the lowest id of the best value."""
    x = _finish(group.raw).float()
    if group.mask is not None:
        x = x.masked_fill(~_allowed(group.mask, 0, VOCAB), float("-inf"))
    best = x == x.max(-1, keepdim=True).values
    ids = torch.arange(VOCAB, device=x.device).expand_as(x)
    return ids.masked_fill(~best, VOCAB).min(-1).values.to(torch.int32)


def _check_shards(group: _Group, want: torch.Tensor) -> None:
    """Every rank samples ``want`` from its shard."""
    device = str(group.raw.device)
    for rank in range(RANKS):
        tokens, _ = _backend(device).sample(group.shard(rank), _info(group))
        assert tokens.dtype == torch.int32
        assert torch.equal(tokens, want)


def _check_whole_rows(group: _Group, want: torch.Tensor) -> None:
    """The sampler picks ``want`` from the whole rows too. Only for rows with
    one finite maximum: the whole-row kernels differ on ties and on rows
    without a number above -inf."""
    x = _finish(group.raw).float() if group.capped else group.raw.float()
    if group.mask is not None:
        x = x.masked_fill(~_allowed(group.mask, 0, VOCAB), float("-inf"))
    x = x.masked_fill(x.isnan(), float("-inf"))
    top = x.max(-1, keepdim=True).values
    assert top.isfinite().all() and ((x == top).sum(-1) == 1).all()
    tokens, _ = _backend(str(group.raw.device)).sample(group.whole(), _info(group))
    assert torch.equal(tokens, want)


LOGITS = ["distinct", "tied", "tied_across_shards", "tied_by_softcap"]
MASKS = ["none", "all_allowed", "best_banned"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("logits", LOGITS)
def test_sample_on_shards_picks_the_lowest_best_token(
    monkeypatch, device, logits, mask
) -> None:
    group = _group(monkeypatch, device, logits, mask, BS)
    _check_shards(group, _targets(group))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask", ["none", "all_allowed", "winner_banned"])
def test_shards_and_whole_rows_agree_on_a_unique_maximum(
    monkeypatch, device, mask
) -> None:
    group = _group(monkeypatch, device, "distinct", "none", BS)
    want = _targets(group)
    if mask != "none":
        allowed = torch.ones_like(group.raw, dtype=torch.bool)
        if mask == "winner_banned":
            # A runner-up in another shard of each row takes over.
            rows = torch.arange(BS, device=device)
            allowed[rows, want.long()] = False
            want = ((want + 3 * SHARD + 7) % VOCAB).to(torch.int32)
            group.raw[rows, want.long()] = 60.0
        group.mask = _Group(group.raw, allowed).mask
    _check_shards(group, want)
    _check_whole_rows(group, want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("synthetic", [None, 4.05])
@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("logits", LOGITS)
def test_verify_on_shards_accepts_the_lowest_best_tokens(
    monkeypatch, device, logits, mask, synthetic
) -> None:
    group = _group(monkeypatch, device, logits, mask, BS * N)
    # Request b drafts b * 3 target tokens, then a token no row predicts.
    candidates = torch.full((BS, N), VOCAB, dtype=torch.int32, device=device)
    targets = _targets(group).view(BS, N)
    for b in range(BS):
        candidates[b, 1 : 1 + 3 * b] = targets[b, : 3 * b]
    results = []
    for rank in (None, 0, 5, 7):
        logits_output = group.targets() if rank is None else group.shard(rank)
        backend = _backend(device, synthetic_acceptance_length=synthetic)
        backend.prepare_step(
            admission_ids=list(range(1, BS + 1)),
            request_pool_indices=list(range(BS)),
            sampling_params_list=None,
            num_tokens_per_req=N,
        )
        predict, lengths = backend.verify(
            logits_output,
            _verify_info(group, candidates, logits_output),
            candidates,
            tree=None,
        )
        results.append((predict.clone(), lengths.clone()))
    for predict, lengths in results[1:]:
        assert torch.equal(predict, results[0][0])
        assert torch.equal(lengths, results[0][1])
    if synthetic is None:
        assert results[0][1].tolist() == [1, 4, 7]
        assert torch.equal(results[0][0].view(BS, N)[2, :7], targets[2, :7])


@pytest.mark.parametrize("device", DEVICES)
def test_packed_verify_on_shards_accepts_the_lowest_best_tokens(
    monkeypatch, device
) -> None:
    group = _group(monkeypatch, device, "tied", "best_banned", BS * N)
    # The packed rows are the first ones; the rest is graph padding.
    starts = torch.tensor([0, 3, 4, 12], dtype=torch.int32, device=device)
    targets = _targets(group)
    candidates = torch.full((BS, N), VOCAB, dtype=torch.int32, device=device)
    candidates[2, 1:] = targets[4:11]
    results = []
    for logits_output in (group.targets(), group.shard(3)):
        backend = _backend(device, enable_packed_verify=True)
        predict, lengths = backend.verify(
            logits_output,
            _verify_info(group, candidates, logits_output),
            candidates,
            tree=None,
            query_start_loc=starts,
        )
        results.append((predict.clone(), lengths.clone()))
    assert torch.equal(results[1][0], results[0][0])
    assert torch.equal(results[1][1], results[0][1])
    assert results[0][1].tolist() == [1, 1, 8]


def _check_cuda_chain_inputs(
    *,
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    target_predict,
    batch_size,
    num_draft_tokens,
    active_mask=None,
) -> None:
    """The input checks of the CUDA ``verify_chain_greedy`` (sampling_chain.cu),
    which reads raw pointers and which other platforms do not run."""
    assert active_mask is None
    shape = (batch_size, num_draft_tokens)
    assert candidates.shape == accept_index.shape == target_predict.shape == shape
    assert predicts.shape == (batch_size * num_draft_tokens,)
    assert accept_token_num.shape == (batch_size,)
    assert target_predict.dtype == torch.int64
    for tensor in (predicts, accept_index, accept_token_num, candidates):
        assert tensor.dtype == torch.int32
    for tensor in (
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        target_predict,
    ):
        assert tensor.is_contiguous()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask", ["none", "best_banned"])
@pytest.mark.parametrize("window", ["chain", "one_token", "packed"])
def test_verify_on_shards_meets_the_cuda_verifier_contract(
    monkeypatch, device, mask, window
) -> None:
    width = 1 if window == "one_token" else N
    group = _group(monkeypatch, device, "distinct", mask, BS * width)
    calls = []
    signature = inspect.signature(greedy_module._verify_chain_greedy)

    def verifier(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        _check_cuda_chain_inputs(**bound)
        calls.append(bound["target_predict"].clone())

    monkeypatch.setattr(greedy_module, "_verify_chain_greedy", verifier)
    candidates = torch.zeros((BS, width), dtype=torch.int32, device=device)
    packed = window == "packed"
    starts = torch.arange(BS + 1, dtype=torch.int32, device=device) * width
    logits_output = group.shard(3)
    _backend(device, enable_packed_verify=packed).verify(
        logits_output,
        _verify_info(group, candidates, logits_output),
        candidates,
        tree=None,
        query_start_loc=starts if packed else None,
    )
    assert len(calls) == 1
    assert torch.equal(calls[0].view(-1), _targets(group).to(torch.int64))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the tree verifier is a GPU kernel"
)
@pytest.mark.parametrize("mask", ["none", "best_banned"])
def test_tree_verify_on_shards_accepts_the_lowest_best_tokens(
    monkeypatch, mask
) -> None:
    group = _group(monkeypatch, "cuda", "tied", mask, BS * N)
    targets = _targets(group).view(BS, N)
    # Every node n > 0 hangs under (n - 1) // 2. Request 1 follows the root's
    # second child and request 2 a path of three drafts.
    parents = torch.tensor([-1, 0, 0, 1, 1, 2, 2, 3], dtype=torch.int32, device="cuda")
    candidates = torch.full((BS, N), VOCAB, dtype=torch.int32, device="cuda")
    candidates[1, 2] = targets[1, 0]
    candidates[2, 1] = targets[2, 0]
    candidates[2, 3] = targets[2, 1]
    candidates[2, 7] = targets[2, 3]
    tree = TreeVerifyBatch(
        parents=parents.expand(BS, N).contiguous(),
        depths=torch.tensor(
            [0, 1, 1, 2, 2, 2, 2, 3], dtype=torch.int32, device="cuda"
        ).repeat(BS, 1),
        draft_q=None,
    )
    predict, lengths = _backend("cuda").verify(
        group.shard(3), _info(group), candidates, tree=tree
    )
    assert lengths.tolist() == [1, 2, 4]
    # The target's picks along each accepted path, root first.
    for b, path in enumerate(([0], [0, 2], [0, 1, 3, 7])):
        assert torch.equal(predict.view(BS, N)[b, : len(path)], targets[b, path])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("with_vocab_mask", [False, True])
def test_warmup_runs_the_served_selection(monkeypatch, device, with_vocab_mask) -> None:
    group = _group(monkeypatch, device, "distinct", "all_allowed", N)
    masks = []
    select = shard_module.vocab_shard_topk

    def record(*args, vocab_mask, **kwargs):
        masks.append(None if vocab_mask is None else vocab_mask.clone())
        select(*args, vocab_mask=vocab_mask, **kwargs)

    dtypes = []
    merge = shard_module.vocab_topk_merge

    def record_merge(pairs, k, softcap, ids_out, values_out, skip_nan):
        dtypes.append(ids_out.dtype)
        merge(pairs, k, softcap, ids_out, values_out, skip_nan=skip_nan)

    monkeypatch.setattr(shard_module, "vocab_shard_topk", record)
    monkeypatch.setattr(shard_module, "vocab_topk_merge", record_merge)
    monkeypatch.setattr(
        shard_module,
        "all_gather_single",
        lambda landing, staged, group: landing.zero_(),
    )
    _backend(device).warmup_vocab_shard_sampling(
        group.shard(0).vocab_shard,
        torch.zeros((1, N), dtype=torch.int32, device=device),
        draft_q=None,
        with_vocab_mask=with_vocab_mask,
        draft_probs=None,
    )
    # Each mask runs for verify's int64 target ids and sample's int32 tokens.
    assert dtypes == [torch.int64, torch.int32] * (1 + with_vocab_mask)
    assert masks[:2] == [None, None] and len(masks) == len(dtypes)
    if with_vocab_mask:
        assert torch.equal(masks[2], group.mask)
        assert torch.equal(masks[3], group.mask[:BS])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask", ["none", "all_allowed"])
def test_a_nan_is_dropped_before_its_shard_picks(monkeypatch, device, mask) -> None:
    group = _group(monkeypatch, device, "distinct", mask, BS)
    want = _targets(group)
    # NaNs on both sides of each winner in its own shard, and in all others.
    for row, winner in enumerate(want.tolist()):
        for token in range((winner + 1) % SHARD, VOCAB, SHARD):
            group.raw[row, token] = float("nan")
        group.raw[row, winner // SHARD * SHARD + (winner - 1) % SHARD] = float("nan")
    _check_shards(group, want)
    if device != "cpu":
        # On a CPU ``torch.argmax``, which takes NaNs, reads the whole rows.
        _check_whole_rows(group, want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask", ["none", "all_allowed"])
def test_a_shard_of_nans_has_no_candidate(monkeypatch, device, mask) -> None:
    group = _group(monkeypatch, device, "distinct", mask, BS)
    # Row 0: numbers in shard 6 only. Row 1: one number. Row 2: none.
    group.raw[:, : 6 * SHARD] = float("nan")
    group.raw[:, 7 * SHARD :] = float("nan")
    group.raw[1:] = float("nan")
    group.raw[0, 6 * SHARD + 17] = 90.0
    group.raw[1, 2 * SHARD + 2599] = -50.0
    want = torch.tensor(
        [6 * SHARD + 17, 2 * SHARD + 2599, -1], dtype=torch.int32, device=device
    )
    _check_shards(group, want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("banned", [False, True])
def test_minus_infinity_beats_a_nan(monkeypatch, device, banned) -> None:
    """A -inf logit, or a banned token (its NaN included), stays a candidate."""
    group = _group(monkeypatch, device, "distinct", "none", BS)
    group.capped = False
    group.raw[:] = float("nan")
    want = torch.tensor(
        [5 * SHARD + 9, 31, 7 * SHARD + 2599], dtype=torch.int32, device=device
    )
    allowed = torch.ones_like(group.raw, dtype=torch.bool)
    for row, token in enumerate(want.tolist()):
        # The lowest of the row's -infs: here and in the last shard.
        for column in (token, VOCAB - 1):
            if banned:
                allowed[row, column] = False
            else:
                group.raw[row, column] = float("-inf")
    if banned:
        group.mask = _Group(group.raw, allowed).mask
    _check_shards(group, want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_signed_zeros_tie(monkeypatch, device, dtype) -> None:
    group = _group(monkeypatch, device, "distinct", "none", BS)
    # The softcap would turn -0.0 into +0.0.
    group.capped = False
    group.raw = -1 - group.raw.abs().to(dtype)
    want = torch.tensor([700, SHARD + 1, 4 * SHARD], dtype=torch.int32, device=device)
    # +0.0 later in the shard of the first -0.0, and in a later shard.
    for row, (token, other) in enumerate(
        ((700, 701), (SHARD + 1, 2 * SHARD - 1), (4 * SHARD, 6 * SHARD + 5))
    ):
        group.raw[row, token] = -0.0
        group.raw[row, other] = 0.0
    _check_shards(group, want)


@pytest.mark.parametrize("device", DEVICES)
def test_a_banned_nan_loses_to_a_finite_token(monkeypatch, device) -> None:
    group = _group(monkeypatch, device, "distinct", "none", BS)
    want = _targets(group)
    allowed = torch.ones_like(group.raw, dtype=torch.bool)
    for row, winner in enumerate(want.tolist()):
        # Banned NaNs beside the winner in its shard and in two other shards.
        offset = (winner + 1) % SHARD
        for step in (0, 1, 3):
            token = (winner // SHARD + step) % RANKS * SHARD + offset
            group.raw[row, token] = float("nan")
            allowed[row, token] = False
    group.mask = _Group(group.raw, allowed).mask
    _check_shards(group, want)
    _check_whole_rows(group, want)


def test_readers_of_whole_rows_keep_the_gather() -> None:
    assert _backend("cpu").vocab_shard_top_k() == 1
    for overrides in (
        {"tp_group": None},
        {"tp_group": (0,)},
        {"enable_output_logprobs": True},
        {"enable_output_cumulative_probs": True},
        {"enable_nan_detection": True},
    ):
        assert _backend("cpu", **overrides).vocab_shard_top_k() is None
