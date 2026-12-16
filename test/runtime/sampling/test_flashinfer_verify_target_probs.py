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

"""The flashinfer verify target law: rows that cut nothing keep the softmax.

Block, synthetic and target-only chain verification outside the bitwise
numerics envelopes read the softmax renormalized in place: a row whose top-k
and top-p cut nothing is neither read nor written by the fused Top-K/Top-P
renorm, a row that cuts matches the out-of-place renorm bitwise, and a greedy
row is one-hot at the lowest index of its largest logit. Bitwise envelopes
and draft-probability chain verification keep the out-of-place renorm.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402
from tokenspeed_kernel.ops.sampling.cuda import (  # noqa: E402
    fused_topk_topp_available,
    fused_topk_topp_prepare,
    fused_topk_topp_renorm,
)
from tokenspeed_kernel.ops.sampling.flashinfer import (  # noqa: E402
    softmax,
    softmax_batch_invariant,
)

from tokenspeed.runtime.sampling.backends.flashinfer import (  # noqa: E402
    verify_target_probabilities,
)
from tokenspeed.runtime.sampling.sampling_params import (  # noqa: E402
    _TOP_K_DISABLED,
)

register_cuda_ci(
    est_time=20,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="the flashinfer sampling kernels run on NVIDIA GPUs",
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and fused_topk_topp_available),
    reason="needs CUDA and the fused Top-K/Top-P renorm",
)

VOCAB = 4099


def _filters() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row filters: greedy, uncut, top-p, top-k, both, greedy, uncut.

    Returns:
        ``(temperatures, top_ks, top_ps)`` CUDA tensors for seven rows.
    """
    temperatures = torch.tensor([1.0, 1.0, 0.8, 0.7, 1.2, 0.7, 0.8])
    top_ks = torch.tensor(
        [1, _TOP_K_DISABLED, _TOP_K_DISABLED, 32, 20, 1, _TOP_K_DISABLED],
        dtype=torch.int32,
    )
    top_ps = torch.tensor([1.0, 1.0, 0.9, 1.0, 0.95, 1.0, 1.0])
    return temperatures.cuda(), top_ks.cuda(), top_ps.cuda()


def _logits(seed: int) -> torch.Tensor:
    """BF16 ``[7, VOCAB]`` logits; greedy row 5 ties at columns 10 and 3000.

    Greedy row 0 has a unique maximum at column 7, inside every vocabulary
    prefix the tests slice.
    """
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(7, VOCAB, generator=generator) * 3.0
    logits[0, 7] = 20.0
    logits[5, [10, 3000]] = 20.0
    return logits.to(torch.bfloat16).cuda()


def _expected_one_hot(logits: torch.Tensor) -> torch.Tensor:
    """FP32 one-hot rows at each row's lowest-index maximum logit."""
    values = logits.float()
    first = (values == values.amax(dim=-1, keepdim=True)).int().argmax(dim=-1)
    return torch.nn.functional.one_hot(first, VOCAB).float()


@torch.inference_mode()
def test_only_rows_that_cut_are_renormalized():
    """Uncut rows equal the softmax, cut rows the out-of-place renorm.

    Greedy rows are one-hot at the lowest index of their largest logit,
    including row 5, whose maximum is tied.
    """
    temperatures, top_ks, top_ps = _filters()
    logits = _logits(seed=1)
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=False,
        draft_residual=False,
    )
    softmax_rows = softmax(logits, temperature=temperatures)
    out_of_place = fused_topk_topp_renorm(
        softmax_rows.clone(),
        top_ks,
        top_ps,
        in_place_skip=False,
        conditional_body=False,
    )
    greedy = top_ks == 1
    uncut = (top_ks == _TOP_K_DISABLED) & (top_ps >= 1.0)
    cut = ~(greedy | uncut)
    assert torch.equal(probs[uncut], softmax_rows[uncut])
    assert torch.equal(probs[cut], out_of_place[cut])
    assert torch.equal(probs[greedy], _expected_one_hot(logits)[greedy])
    assert probs[5, 10] == 1.0


@torch.inference_mode()
def test_bitwise_envelope_renormalizes_every_row_out_of_place():
    """A bitwise envelope reads the batch-invariant out-of-place renorm."""
    temperatures, top_ks, top_ps = _filters()
    logits = _logits(seed=2)
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=True,
        draft_residual=False,
    )
    expected = fused_topk_topp_renorm(
        softmax_batch_invariant(logits, temperature=temperatures),
        top_ks,
        top_ps,
        in_place_skip=False,
        conditional_body=False,
    )
    assert torch.equal(probs, expected)


@torch.inference_mode()
def test_draft_residual_renormalizes_every_row_out_of_place():
    """Draft-probability chain verify reads the out-of-place renorm.

    Its residual draw needs every row normalized by the renorm, so rows that
    cut nothing are rewritten as well, with the ordinary softmax.
    """
    temperatures, top_ks, top_ps = _filters()
    logits = _logits(seed=5)
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=False,
        draft_residual=True,
    )
    expected = fused_topk_topp_renorm(
        softmax(logits, temperature=temperatures),
        top_ks,
        top_ps,
        in_place_skip=False,
        conditional_body=False,
    )
    assert torch.equal(probs, expected)


def _sub_tile_logits(seed: int) -> torch.Tensor:
    """BF16 ``[7, 512]`` logits; greedy row 5 ties at columns 10 and 300."""
    logits = _logits(seed)[:, :512].contiguous()
    logits[5, 300] = 20.0
    return logits


@pytest.mark.parametrize(
    "bitwise_envelope, draft_residual",
    [(False, False), (True, False), (False, True)],
)
@torch.inference_mode()
def test_sub_tile_vocabulary_keeps_every_row_normalized(
    bitwise_envelope: bool, draft_residual: bool
):
    """A vocabulary under the fused radix tile keeps every row normalized.

    Each row sums to one, the top-k 32 row keeps exactly 32 tokens, rows that
    cut nothing stay proportional to the softmax, and greedy rows are one-hot
    at the lowest index of their largest logit, including the tied row 5.
    """
    temperatures, top_ks, top_ps = _filters()
    logits = _sub_tile_logits(seed=6)
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=bitwise_envelope,
        draft_residual=draft_residual,
    )
    torch.testing.assert_close(
        probs.sum(dim=-1), torch.ones(7, device="cuda"), rtol=0, atol=1e-6
    )
    assert int((probs[3] > 0).sum()) == 32
    uncut = (top_ks == _TOP_K_DISABLED) & (top_ps >= 1.0)
    torch.testing.assert_close(
        probs[uncut],
        softmax(logits, temperature=temperatures)[uncut],
        rtol=1e-5,
        atol=0,
    )
    greedy = top_ks == 1
    one_hot = torch.nn.functional.one_hot(
        torch.tensor([7, 10], device="cuda"), 512
    ).float()
    assert torch.equal(probs[greedy], one_hot)


@torch.inference_mode()
def test_sub_tile_vocabulary_retains_no_device_storage():
    """An eager sub-tile verify leaves nothing reserved once it returns.

    Weight release must free all runtime storage, so the filter may use
    transient scratch only; the softmax's persistent workspace is created
    before the baseline is taken.
    """
    temperatures, top_ks, top_ps = _filters()
    logits = _sub_tile_logits(seed=8)
    softmax(logits, temperature=temperatures)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_reserved()
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=False,
        draft_residual=False,
    )
    del probs
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_reserved() == baseline


@torch.inference_mode()
def test_graph_replay_follows_each_rows_filters():
    """A captured target law follows new logits and new per-row filters.

    Between capture and replay, rows move between greedy, uncut and cutting
    filters; the replayed probabilities match an eager call on the new
    inputs bitwise.
    """
    fused_topk_topp_prepare("cuda")
    temperatures, top_ks, top_ps = _filters()
    logits = _logits(seed=3)

    def run() -> torch.Tensor:
        return verify_target_probabilities(
            logits,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            bitwise_envelope=False,
            draft_residual=False,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replayed = run()
        logits.copy_(_logits(seed=4))
        top_ks.copy_(top_ks.roll(1))
        top_ps.copy_(top_ps.roll(1))
        temperatures.copy_(temperatures.roll(1))
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(replayed, run())


@torch.inference_mode()
def test_graph_replay_skips_filters_only_for_batches_that_need_none():
    """A replay whose rows neither cut nor are greedy equals the softmax.

    The capture holds cutting and greedy rows; the first replay has every
    row uncut and must return the plain softmax rows, and a second replay
    with filters again must match an eager call bitwise.
    """
    fused_topk_topp_prepare("cuda")
    temperatures, top_ks, top_ps = _filters()
    logits = _logits(seed=7)
    filters = (top_ks.clone(), top_ps.clone())

    def run() -> torch.Tensor:
        return verify_target_probabilities(
            logits,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            bitwise_envelope=False,
            draft_residual=False,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replayed = run()
        top_ks.fill_(_TOP_K_DISABLED)
        top_ps.fill_(1.0)
        graph.replay()
        unfiltered = replayed.clone()
        top_ks.copy_(filters[0])
        top_ps.copy_(filters[1])
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(unfiltered, softmax(logits, temperature=temperatures))
    assert torch.equal(replayed, run())
