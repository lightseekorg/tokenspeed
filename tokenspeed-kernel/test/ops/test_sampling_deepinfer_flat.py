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

"""Portable Triton draws and graph replay with one token per integer group."""

import pytest
import torch
from deepinfer_cases import (
    _ACCELERATOR,
    _DEVICE,
    _PLATFORM,
    check_integer_draw_and_batch_invariance,
    check_tree_pairing,
    inputs,
    sample,
)
from deepinfer_reference import _draw


@pytest.mark.parametrize("vocab", [4, 264, 4096])
def test_integer_draw_and_batch_invariance(vocab):
    check_integer_draw_and_batch_invariance(vocab)


@pytest.mark.parametrize("vocab", [8, 264])
def test_tree_pairing(vocab):
    check_tree_pairing(vocab)


def test_stable_top_p_before_k_and_empty():
    x = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [3.0, 2.0, 1.0, 0.0], [-torch.inf] * 4], device=_DEVICE
    )
    args = inputs(3, 4)
    args[1].fill_(0.5)
    args[2].fill_(2)
    ids, probs, _ = sample(
        x, *args, draft_probs=None, draft_ids=None, verify=None, eos_token_id=3
    )
    assert probs[0].cpu().tolist() == [0.5, 0.5, 0.0, 0.0]
    assert probs[1].cpu().tolist() == [1.0, 0.0, 0.0, 0.0]
    assert ids[2].item() == 3
    assert probs[2].cpu().tolist() == [0.0, 0.0, 0.0, 1.0]


def test_greedy_near_tie_and_graph_replay():
    logits = torch.tensor([[0.0, 1e-8, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], device=_DEVICE)
    args = inputs(2, 4)
    args[2].fill_(1)
    kw = dict(draft_probs=None, draft_ids=None, verify=None, eos_token_id=0)
    ids, _, _ = sample(logits, *args, **kw)
    assert ids.cpu().tolist() == [1, 0]
    # Warm every op and Triton specialization before capture.
    for _ in range(3):
        sample(logits, *args, **kw)
    graph = torch.npu.NPUGraph() if _PLATFORM.is_npu else torch.cuda.CUDAGraph()
    with _ACCELERATOR.graph(graph):
        captured, _, _ = sample(logits, *args, **kw)
    logits.copy_(
        torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 0.0]], device=_DEVICE)
    )
    graph.replay()
    _ACCELERATOR.synchronize()
    assert captured.cpu().tolist() == [3, 1]


@pytest.mark.parametrize("wide", [False, True])
def test_rejection_modulo_retry_and_unsigned_seeds(wide):
    from tokenspeed_kernel.thirdparty.deepinfer.triton.sampling import (
        _draw as device_draw,
    )

    masses = (
        [2147483649, 3000000000, 17, 1]
        if not wide
        else [4611686018427387905, 6000000000000000000, 17, 1]
    )
    seeds = [-1, 0, 12345678, -2147483648]
    positions = [100, 200, 300, 400]
    actual = device_draw(
        torch.tensor(masses, device=_DEVICE),
        torch.tensor(seeds, device=_DEVICE),
        torch.tensor(positions, device=_DEVICE),
        wide=wide,
    )
    assert actual.cpu().tolist() == [
        _draw(s, p, m, wide) for s, p, m in zip(seeds, positions, masses)
    ]


def test_transform_matches_independent_cpu_reference():
    torch.manual_seed(101)
    x = torch.randn(16, 264)
    x[0, 10:] = -torch.inf
    args = inputs(16, 264)
    temperatures = torch.linspace(0.1, 2.0, 16)
    top_ps = torch.linspace(0.15, 1.0, 16)
    top_ks = torch.tensor([1, 2, 7, 40, 0, -1, 264, 1000] * 2, dtype=torch.int32)
    args[0].copy_(temperatures)
    args[1].copy_(top_ps)
    args[2].copy_(top_ks)
    _, actual, _ = sample(
        x.to(_DEVICE),
        *args,
        draft_probs=None,
        draft_ids=None,
        verify=None,
        eos_token_id=0,
    )
    order = torch.argsort(x, descending=True, stable=True)
    probabilities = (x / temperatures[:, None]).softmax(-1)
    sorted_p = probabilities.gather(1, order)
    remove = (top_ps < 1)[:, None] & (
        torch.nn.functional.pad(sorted_p.cumsum(-1)[:, :-1], (1, 0)) >= top_ps[:, None]
    )
    remove |= ((top_ks > 0) & (top_ks < 264))[:, None] & (
        torch.arange(264) >= top_ks[:, None]
    )
    sorted_p.masked_fill_(remove, 0)
    sorted_p /= sorted_p.sum(-1, keepdim=True)
    expected = torch.zeros_like(x).scatter_(1, order, sorted_p)
    assert torch.equal(actual.cpu() > 0, expected > 0)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-7, rtol=2e-6)


def test_verify_graph_replays_probabilities_and_flags():
    logits = torch.zeros(2, 8, device=_DEVICE)
    q = torch.full_like(logits, 0.125)
    candidate = torch.zeros(2, device=_DEVICE, dtype=torch.int32)
    verify = torch.ones(2, device=_DEVICE, dtype=torch.bool)
    args = inputs(2, 8)
    kwargs = dict(draft_probs=q, draft_ids=candidate, verify=verify, eos_token_id=0)
    for _ in range(3):
        sample(logits, *args, **kwargs)
    graph = torch.npu.NPUGraph() if _PLATFORM.is_npu else torch.cuda.CUDAGraph()
    with _ACCELERATOR.graph(graph):
        ids, probs, accepted = sample(logits, *args, **kwargs)
    logits[:, 1].fill_(100.0)
    verify[0] = False
    graph.replay()
    _ACCELERATOR.synchronize()
    assert ids.cpu().tolist() == [1, 1]
    assert accepted.cpu().tolist() == [True, False]
    assert probs[:, 1].cpu().tolist() == [1.0, 1.0]


def test_exact_top_p_boundary_matches_fused_kernel():
    x = torch.zeros(1, 4, device=_DEVICE)
    args = inputs(1, 4)
    args[1].fill_(0.25)
    args[2].fill_(3)
    ids, probs, _ = sample(
        x, *args, draft_probs=None, draft_ids=None, verify=None, eos_token_id=0
    )
    assert ids.cpu().tolist() == [0]
    assert probs.cpu().tolist() == [[1.0, 0.0, 0.0, 0.0]]


def test_zero_temperature_forces_original_logit_argmax():
    x = torch.tensor([[0.0, 0.0, -1.0, -2.0], [0.0, 1e-8, 0.0, 0.0]], device=_DEVICE)
    args = inputs(2, 4)
    args[0].zero_()
    ids, probs, _ = sample(
        x, *args, draft_probs=None, draft_ids=None, verify=None, eos_token_id=2
    )
    assert ids.cpu().tolist() == [0, 1]
    assert probs.cpu().tolist() == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]


@pytest.mark.parametrize("wide", [False, True])
def test_zero_integer_draw_mass_is_invalid(wide):
    from tokenspeed_kernel.thirdparty.deepinfer.triton.sampling import (
        _draw as device_draw,
    )

    mass = torch.tensor([0, 1], device=_DEVICE, dtype=torch.int64)
    seed = torch.zeros_like(mass)
    assert device_draw(mass, seed, seed, wide=wide).cpu().tolist() == [-1, 0]


def test_zero_draft_mass_is_rejected_without_hanging():
    x = torch.zeros((2, 64), device=_DEVICE)
    ids, _, accepted = sample(
        x,
        *inputs(2, 64),
        draft_probs=torch.zeros_like(x),
        draft_ids=torch.zeros(2, device=_DEVICE, dtype=torch.int32),
        verify=torch.ones(2, device=_DEVICE, dtype=torch.bool),
        eos_token_id=2,
    )
    assert ids.cpu().tolist() == [-1, -1]
    assert not accepted.any()


@pytest.mark.skipif(not _PLATFORM.is_npu, reason="Ascend launch limit")
def test_ascend_row_limit_fails_before_launch():
    logits = torch.zeros(65536, 4, device=_DEVICE)
    with pytest.raises(ValueError, match="65535 rows"):
        sample(
            logits,
            *inputs(65536, 4),
            draft_probs=None,
            draft_ids=None,
            verify=None,
            eos_token_id=2,
        )
