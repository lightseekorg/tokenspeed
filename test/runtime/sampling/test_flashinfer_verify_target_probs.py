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

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402
from tokenspeed_kernel.numerics.torch.sampling import (  # noqa: E402
    torch_topk_topp_renorm,
)
from tokenspeed_kernel.ops.sampling.cuda import (  # noqa: E402
    fused_topk_topp_available,
    fused_topk_topp_prepare,
    fused_topk_topp_renorm,
)
from tokenspeed_kernel.ops.sampling.flashinfer import (  # noqa: E402
    softmax,
    softmax_batch_invariant,
)

from tokenspeed.runtime.sampling.backends import (  # noqa: E402
    flashinfer as flashinfer_backend,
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

    Each row sums to one, the top-k 32 row matches FlashInfer threshold
    renormalization (including boundary ties), rows that cut nothing stay
    proportional to the softmax, and greedy rows are one-hot at the lowest
    index of their largest logit, including the tied row 5.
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
    base_probs = softmax(logits, temperature=temperatures)
    torch.testing.assert_close(
        probs[3],
        torch_topk_topp_renorm(base_probs, top_ks, top_ps)[3],
        rtol=1e-5,
        atol=1e-7,
    )
    uncut = (top_ks == _TOP_K_DISABLED) & (top_ps >= 1.0)
    torch.testing.assert_close(
        probs[uncut],
        base_probs[uncut],
        rtol=1e-5,
        atol=0,
    )
    greedy = top_ks == 1
    one_hot = torch.nn.functional.one_hot(
        torch.tensor([7, 10], device="cuda"), 512
    ).float()
    assert torch.equal(probs[greedy], one_hot)


@pytest.mark.parametrize("bitwise_envelope", [False, True])
@torch.inference_mode()
def test_sub_tile_uniform_top_p_keeps_all_tied_tokens(bitwise_envelope: bool):
    """A uniform sub-tile row under top-p retains every token tied at cutoff.

    With 512 equal logits, top-k disabled, and top_p=0.5, the cumulative-mass
    cutoff equals the shared probability so all 512 tokens stay uniform.
    """
    vocab = 512
    logits = torch.zeros((1, vocab), dtype=torch.bfloat16, device="cuda")
    temperatures = torch.ones((1,), dtype=torch.float32, device="cuda")
    top_ks = torch.tensor([_TOP_K_DISABLED], dtype=torch.int32, device="cuda")
    top_ps = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=bitwise_envelope,
        draft_residual=False,
    )
    expected = torch.full((1, vocab), 1.0 / vocab, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(probs, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("bitwise_envelope", [False, True])
@torch.inference_mode()
def test_sub_tile_top_k_tie_retains_all_boundary_tokens(bitwise_envelope: bool):
    """A sub-tile non-greedy row retains all tokens tied at the kth value.

    With 512 tokens, equal maxima at IDs 7, 10, and 20, top_k=2, and top_p=1,
    all three tied maxima survive with equal mass 1/3.
    """
    vocab = 512
    logits = torch.full((1, vocab), -10.0, dtype=torch.bfloat16, device="cuda")
    logits[0, [7, 10, 20]] = 5.0
    temperatures = torch.ones((1,), dtype=torch.float32, device="cuda")
    top_ks = torch.tensor([2], dtype=torch.int32, device="cuda")
    top_ps = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=bitwise_envelope,
        draft_residual=False,
    )
    expected = torch.zeros((1, vocab), dtype=torch.float32, device="cuda")
    expected[0, [7, 10, 20]] = 1.0 / 3.0
    torch.testing.assert_close(probs, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("bitwise_envelope", [False, True])
@torch.inference_mode()
def test_sub_tile_top_p_normalizes_before_cutoff_when_top_k_disabled(
    bitwise_envelope: bool,
):
    """Top-p normalizes an FP32 softmax row whose sum falls just below one.

    With logits ``[0, -16.5, -16.5, -ln(4)]`` and all other entries masked,
    the unnormalized FP32 softmax row sums below ``1.0`` so token 0 alone
    exceeds ``top_p=0.7999999`` only after dividing by the row sum.
    """
    vocab = 512
    logits = torch.full((1, vocab), float("-inf"), dtype=torch.float32, device="cuda")
    logits[0, :4] = torch.tensor(
        [0.0, -16.5, -16.5, -math.log(4.0)], dtype=torch.float32, device="cuda"
    )
    temperatures = torch.ones((1,), dtype=torch.float32, device="cuda")
    top_ks = torch.tensor([_TOP_K_DISABLED], dtype=torch.int32, device="cuda")
    top_ps = torch.tensor([0.7999999], dtype=torch.float32, device="cuda")
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=bitwise_envelope,
        draft_residual=False,
    )
    expected = torch.zeros((1, vocab), dtype=torch.float32, device="cuda")
    expected[0, 0] = 1.0
    torch.testing.assert_close(probs, expected, rtol=0, atol=1e-6)


@torch.inference_mode()
def test_sub_tile_vocabulary_retains_no_device_storage():
    """An eager sub-tile verify leaves nothing reserved once it returns.

    Weight release must free all runtime storage, so the filter may use
    transient scratch only; the softmax's persistent workspace is created
    before the baseline is taken, and a fresh stream prevents an earlier
    test's FlashInfer per-stream cache from masking a regression.
    """
    temperatures, top_ks, top_ps = _filters()
    logits = _sub_tile_logits(seed=8)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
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


@pytest.mark.parametrize("bitwise_envelope", [False, True])
@torch.inference_mode()
def test_disabled_fused_filter_pins_tied_greedy_maxima(
    monkeypatch: pytest.MonkeyPatch, bitwise_envelope: bool
):
    """Disabling the fused filter still pins tied greedy rows to lowest ID.

    With ``_FUSED_TOPK_TOPP_AVAILABLE`` false (as under
    ``TS_DISABLE_FUSED_TOPK_TOPP=1``), a greedy row with equal maxima at IDs
    7 and 10 becomes one-hot at ID 7 instead of splitting mass across ties.
    """
    monkeypatch.setattr(flashinfer_backend, "_FUSED_TOPK_TOPP_AVAILABLE", False)
    vocab = 512
    logits = torch.full((2, vocab), -10.0, dtype=torch.bfloat16, device="cuda")
    logits[0, [7, 10]] = 5.0
    logits[1, [7, 10, 20]] = 5.0
    temperatures = torch.ones((2,), dtype=torch.float32, device="cuda")
    top_ks = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    top_ps = torch.tensor([1.0, 1.0], dtype=torch.float32, device="cuda")
    probs = verify_target_probabilities(
        logits,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        bitwise_envelope=bitwise_envelope,
        draft_residual=False,
    )
    greedy_expected = torch.nn.functional.one_hot(
        torch.tensor(7, device="cuda"), vocab
    ).float()
    assert torch.equal(probs[0], greedy_expected)
    tied_topk_expected = torch.zeros((vocab,), dtype=torch.float32, device="cuda")
    tied_topk_expected[[7, 10, 20]] = 1.0 / 3.0
    torch.testing.assert_close(probs[1], tied_topk_expected, rtol=1e-6, atol=1e-6)
