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

"""The SM107 cluster split-K behind two Kimi K3 MoE front projections.

One TP8 rank's routed latent shard (BF16 straight into a strided mailbox block)
and shared-expert gate/up (BF16, then SiTU) at the decode widths the split-K
serves. Inputs are integers in [-2, 2], so every FP32 partial sum is exact in
any order and each output must equal the exact product rounded once to BF16.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from tokenspeed_kernel import compile_monitor
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.activation import situ_and_mul
from tokenspeed_kernel.ops.gemm import (
    _KIMI3_SHARED_SPLITK_ROWS,
    cute_dsl,
    kimi3_shared_situ_projection,
)
from tokenspeed_kernel.ops.gemm.cute_dsl import (
    SPLITK_PROJECTION_CTAS,
    cute_dsl_splitk_projection,
    splitk_projection_tactic,
)
from tokenspeed_kernel.ops.moe._cute_dsl.latent_down import (
    _DOWN_SENTINEL,
    _SPLITK_ROWS,
    _MulticastVaGemm,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from torch.profiler import ProfilerActivity, profile
from utils import assert_no_cute_compile

_platform = current_platform()
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not _platform.is_nvidia
    or _platform.arch_version != ArchVersion(10, 7),
    reason="SM107 required",
)

HIDDEN, LATENT_SHARD, LATENT, SHARED_GATE_UP = 7168, 448, 3584, 1536
# The last rank's block ends at the row's end, so a store past it lands in the next row.
LAST_RANK = LATENT // LATENT_SHARD - 1
BLOCK = slice(LAST_RANK * LATENT_SHARD, LATENT)
BETA, LINEAR_BETA = 10.0, 8.0
# The mailbox word as a signed int32: -0 in both BF16 lanes.
SENTINEL = _DOWN_SENTINEL - (1 << 32)


def _integers(*shape: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randint(-2, 3, shape, device="cuda", generator=generator)
    return values.bfloat16()


def _exact(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x.double() @ w.double().T).bfloat16()


def _nan(*shape: int) -> torch.Tensor:
    return torch.full(shape, float("nan"), device="cuda", dtype=torch.bfloat16)


def _outside_is_nan(mailbox: torch.Tensor, m: int) -> bool:
    outside = torch.ones(mailbox.shape, dtype=torch.bool, device="cuda")
    outside[:m, BLOCK] = False
    return bool(mailbox[outside].isnan().all())


def _kernels(fn: Callable[[], object]) -> list[str]:
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    cuda = torch.autograd.DeviceType.CUDA
    return [event.name for event in prof.events() if event.device_type == cuda]


def _ran_split_k(fn: Callable[[], object]) -> bool:
    return any("SplitKGemm" in name for name in _kernels(fn))


def _shared(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return kimi3_shared_situ_projection(x, w, beta=BETA, linear_beta=LINEAR_BETA)


@pytest.mark.parametrize(
    "n, rows",
    [(LATENT_SHARD, _SPLITK_ROWS), (SHARED_GATE_UP, _KIMI3_SHARED_SPLITK_ROWS)],
    ids=["latent", "shared_gate_up"],
)
def test_every_served_row_gets_a_fitting_tactic_and_exact_output(
    n: int, rows: range
) -> None:
    x = _integers(rows.stop - 1, HIDDEN, seed=n)
    w = _integers(n, HIDDEN, seed=n + 1)
    exact = _exact(x, w)
    for m in rows:
        out = _nan(m, n)
        tactic = splitk_projection_tactic(
            x[:m], w, out, rows=rows, max_ctas=SPLITK_PROJECTION_CTAS
        )
        assert tactic is not None, m
        mma_m, mma_n, split, _ = tactic
        assert n // mma_m * -(-m // mma_n) * split <= _platform.sm_count // 2, m
        cute_dsl_splitk_projection(x[:m], w, out, tactic)
        assert torch.equal(out, exact[:m]), m


@pytest.mark.parametrize(
    "max_ctas", [_platform.sm_count // 2, _platform.sm_count], ids=["served", "full"]
)
@pytest.mark.parametrize("m", [65, 72, 100, 128, 136, 144, 176, 192])
def test_mailbox_block_is_exact_and_contained(m: int, max_ctas: int) -> None:
    x = _integers(m, HIDDEN, seed=m)
    w = _integers(LATENT_SHARD, HIDDEN, seed=1)
    mailbox = _nan(m + 8, LATENT)
    block = mailbox[:m, BLOCK]
    tactic = splitk_projection_tactic(x, w, block, rows=_SPLITK_ROWS, max_ctas=max_ctas)
    cute_dsl_splitk_projection(x, w, block, tactic)
    assert torch.equal(block, _exact(x, w))
    assert _outside_is_nan(mailbox, m)


@pytest.mark.parametrize("m", [72, 128])
def test_latent_producer_publishes_its_block_through_the_split_k(m: int) -> None:
    capacity = 136
    mailbox = torch.empty(capacity, LATENT, device="cuda", dtype=torch.bfloat16)
    words = mailbox.view(torch.int32)
    words.fill_(SENTINEL)
    producer = _MulticastVaGemm(
        multicast_ptr=mailbox.data_ptr(),
        rank=LAST_RANK,
        shard_dim=LATENT_SHARD,
        latent_size=LATENT,
        max_m=capacity,
        device=mailbox.device,
        publish_gemm=None,
        rank_major=False,
    )
    x = _integers(m, HIDDEN, seed=10 + m)
    w = _integers(LATENT_SHARD, HIDDEN, seed=11)
    assert _ran_split_k(lambda: producer(x, w, mailbox, mailbox.data_ptr()))
    assert torch.equal(mailbox[:m, BLOCK], _exact(x, w))
    untouched = torch.ones(words.shape, dtype=torch.bool, device="cuda")
    untouched[:m, LAST_RANK * LATENT_SHARD // 2 :] = False
    assert (words[untouched] == SENTINEL).all()


def test_graph_replay_reads_the_activations_written_after_capture() -> None:
    m = 128
    x = _integers(m, HIDDEN, seed=20)
    w = _integers(LATENT_SHARD, HIDDEN, seed=21)
    mailbox = _nan(m, LATENT)
    block = mailbox[:, BLOCK]
    tactic = splitk_projection_tactic(
        x, w, block, rows=_SPLITK_ROWS, max_ctas=SPLITK_PROJECTION_CTAS
    )
    cute_dsl_splitk_projection(x, w, block, tactic)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cute_dsl_splitk_projection(x, w, block, tactic)
    x.copy_(_integers(m, HIDDEN, seed=22))
    mailbox.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(block, _exact(x, w))
    assert _outside_is_nan(mailbox, m)


@pytest.mark.parametrize(
    "m, split_k", [(72, True), (128, True), (136, True), (512, True), (513, False)]
)
def test_shared_situ_takes_the_split_k_inside_its_window(m: int, split_k: bool) -> None:
    x = _integers(m, HIDDEN, seed=30 + m)
    w = _integers(SHARED_GATE_UP, HIDDEN, seed=31)
    assert _ran_split_k(lambda: _shared(x, w)) == split_k
    gate_up = torch.nn.functional.linear(x, w)
    reference = situ_and_mul(gate_up, beta=BETA, linear_beta=LINEAR_BETA)
    assert torch.equal(_shared(x, w), reference)


def test_rows_sharing_a_tile_reuse_one_compile() -> None:
    w = _integers(SHARED_GATE_UP, HIDDEN, seed=40)
    _shared(_integers(128, HIDDEN, seed=41), w)
    with assert_no_cute_compile():
        for m in (113, 120, 127):
            _shared(_integers(m, HIDDEN, seed=41 + m), w)


def test_serving_declines_a_tactic_startup_did_not_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cute_dsl, "_splitk_compiled", set())
    monkeypatch.setattr(compile_monitor, "_serving", True)
    x = _integers(72, HIDDEN, seed=50)
    w = _integers(SHARED_GATE_UP, HIDDEN, seed=51)
    rows = _KIMI3_SHARED_SPLITK_ROWS
    assert (
        splitk_projection_tactic(x, w, None, rows=rows, max_ctas=SPLITK_PROJECTION_CTAS)
        is None
    )
    assert not _ran_split_k(lambda: _shared(x, w))
    monkeypatch.setattr(compile_monitor, "_serving", False)
    _shared(x, w)
    monkeypatch.setattr(compile_monitor, "_serving", True)
    assert (
        splitk_projection_tactic(x, w, None, rows=rows, max_ctas=SPLITK_PROJECTION_CTAS)
        is not None
    )
    with assert_no_cute_compile():
        assert _ran_split_k(lambda: _shared(x, w))


@pytest.mark.parametrize("case", ["inner dimensions", "output shape", "K split"])
def test_mismatched_operands_raise(case: str) -> None:
    x = _integers(128, HIDDEN, seed=60)
    w = _integers(LATENT_SHARD, HIDDEN, seed=61)
    out = torch.empty(128, LATENT_SHARD, device="cuda", dtype=torch.bfloat16)
    mma_m, mma_n, _, stages = splitk_projection_tactic(
        x, w, out, rows=_SPLITK_ROWS, max_ctas=SPLITK_PROJECTION_CTAS
    )
    short = HIDDEN - 128
    x_short, w_short = x[:, :short].contiguous(), w[:, :short].contiguous()
    operands = {
        "inner dimensions": (x, w_short, out, (mma_m, mma_n, 1, stages)),
        "output shape": (x, w, out[:64], (mma_m, mma_n, 1, stages)),
        # 55 K tiles do not split two ways.
        "K split": (x_short, w_short, out, (mma_m, mma_n, 2, stages)),
    }
    with pytest.raises(ValueError):
        cute_dsl_splitk_projection(*operands[case])


@triton.jit
def _poll_words(
    words,
    seen,
    count,
    row_words: tl.constexpr,
    row_stride,
    first_word,
    sentinel: tl.constexpr,
    max_polls: tl.constexpr,
    block_words: tl.constexpr,
):
    """Record each word's first value other than the sentinel, read as 32 bits."""
    index = tl.program_id(0) * block_words + tl.arange(0, block_words)
    pending = index < count
    pointers = words + index // row_words * row_stride + first_word + index % row_words
    first = tl.full([block_words], sentinel, tl.int32)
    polls = 0
    while (tl.max(pending.to(tl.int32), axis=0) > 0) & (polls < max_polls):
        word = tl.load(pointers, mask=pending, other=sentinel, volatile=True)
        first = tl.where(pending & (word != sentinel), word, first)
        pending = pending & (word == sentinel)
        polls += 1
    tl.store(seen + index, first, mask=index < count)


@pytest.mark.parametrize("m", [72, 128, 192])
def test_a_concurrent_word_poller_sees_no_torn_word(m: int) -> None:
    x = _integers(m, HIDDEN, seed=70 + m)
    w = _integers(LATENT_SHARD, HIDDEN, seed=71)
    mailbox = torch.empty(m, LATENT, device="cuda", dtype=torch.bfloat16)
    words = mailbox.view(torch.int32)
    block = mailbox[:, BLOCK]
    tactic = splitk_projection_tactic(
        x, w, block, rows=_SPLITK_ROWS, max_ctas=SPLITK_PROJECTION_CTAS
    )
    cute_dsl_splitk_projection(x, w, block, tactic)
    count, row_words = m * LATENT_SHARD // 2, LATENT_SHARD // 2
    seen = torch.empty(count, device="cuda", dtype=torch.int32)
    producer, poller = torch.cuda.Stream(), torch.cuda.Stream()
    for _ in range(3):
        words.fill_(SENTINEL)
        torch.cuda.synchronize()
        with torch.cuda.stream(producer):
            # Hold the GEMM back until the poller is resident and spinning.
            torch.cuda._sleep(2_000_000)
            cute_dsl_splitk_projection(x, w, block, tactic)
        with torch.cuda.stream(poller):
            _poll_words[(triton.cdiv(count, 1024),)](
                words,
                seen,
                count,
                row_words,
                LATENT // 2,
                LAST_RANK * row_words,
                SENTINEL,
                1 << 24,
                1024,
                num_warps=8,
            )
        torch.cuda.synchronize()
        final = words[:, LAST_RANK * row_words :].reshape(-1)
        assert (seen != SENTINEL).all(), "the poller timed out"
        assert torch.equal(seen, final)


def test_a_row_pitch_the_kernel_was_not_compiled_for_is_declined() -> None:
    wide = _integers(128, HIDDEN + 8, seed=3)
    w = _integers(LATENT_SHARD, HIDDEN, seed=4)
    budget = SPLITK_PROJECTION_CTAS
    assert (
        splitk_projection_tactic(
            wide[:, :HIDDEN], w, None, rows=_SPLITK_ROWS, max_ctas=budget
        )
        is None
    )
    assert (
        splitk_projection_tactic(
            wide[:, :HIDDEN].contiguous(), w, None, rows=_SPLITK_ROWS, max_ctas=budget
        )
        is not None
    )
