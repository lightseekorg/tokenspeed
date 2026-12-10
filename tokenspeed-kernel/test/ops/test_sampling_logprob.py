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

"""``sampling.blockwise_logprobs`` and its portable block-sumexp leaf.

The tree is what matters: one row's result must depend only on the vocab
size and that row's own values, never on the batch it shares. Equality with
``torch.log_softmax`` holds up to the two trees' rounding and is documented
here with a tolerance, not asserted bitwise.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.sampling import blockwise_logprobs
from tokenspeed_kernel.ops.sampling.torch import torch_block_sumexp
from tokenspeed_kernel.registry import KernelRegistry, register_kernel
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)

BLOCK = 32768
VOCAB = 4 * BLOCK


def _logits(rows: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(rows, VOCAB, generator=gen) * 4


def _bits(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # A NaN's payload depends on the CPU kernels (aarch64 gives a half-precision
    # row's NaN as 0x7fffffff), so every NaN compares as the default NaN.
    return torch.where(values.isnan(), float("nan"), values).view(dtype)


def test_leaf_is_registered_as_the_batch_invariant_torch_solution():
    spec = KernelRegistry.get().get_by_name("torch_block_sumexp")
    assert spec is not None
    assert spec.family == "sampling" and spec.mode == "block_sumexp"
    assert spec.solution == "torch"
    assert "batch_invariant" in spec.features
    kernel = select_kernel(
        "sampling",
        "block_sumexp",
        format_signature(shifted=dense_tensor_format(torch.float32)),
        features=frozenset({"batch_invariant"}),
    )
    assert kernel.name == "torch_block_sumexp"


def test_block_sumexp_is_a_fixed_pairwise_tree():
    shifted = _logits(3, 1) - 20.0
    sums = torch_block_sumexp(shifted, block_size=BLOCK)
    assert sums.shape == (3, VOCAB // BLOCK)
    # Hand-rolled halving tree over one block of one row.
    values = torch.exp(shifted[1, BLOCK : 2 * BLOCK])
    while values.numel() > 1:
        half = values.numel() // 2
        values = values[:half] + values[half:]
    assert torch.equal(sums[1, 1], values[0])
    # And it is a sum, up to fp32 reassociation.
    torch.testing.assert_close(
        sums, torch.exp(shifted).view(3, -1, BLOCK).sum(-1), rtol=1e-5, atol=0
    )
    # A non-contiguous input (a column slice of a wider matrix) folds to the
    # same bits, and the input itself is never written.
    wide = torch.cat((shifted, torch.full((3, 7), 5.0)), dim=1)
    strided = wide[:, :VOCAB]
    assert not strided.is_contiguous()
    before = strided.clone()
    assert torch.equal(torch_block_sumexp(strided, block_size=BLOCK), sums)
    assert torch.equal(strided, before)
    with pytest.raises(ValueError, match="power of two"):
        torch_block_sumexp(shifted, block_size=3000)
    with pytest.raises(ValueError, match="multiple"):
        torch_block_sumexp(shifted[:, : VOCAB - 1], block_size=BLOCK)


def test_logprobs_do_not_depend_on_the_batch():
    logits = _logits(6, 2)
    targets = torch.randint(0, VOCAB, (6,), generator=torch.Generator().manual_seed(3))
    full = blockwise_logprobs(logits, targets, vocab_block=BLOCK, form="direct")
    solo = blockwise_logprobs(
        logits[2:3], targets[2:3], vocab_block=BLOCK, form="direct"
    )
    assert torch.equal(full[2], solo[0])
    permutation = torch.tensor([5, 0, 3, 1, 4, 2])
    shuffled = blockwise_logprobs(
        logits[permutation], targets[permutation], vocab_block=BLOCK, form="direct"
    )
    assert torch.equal(shuffled, full[permutation])
    # Run invariance, and the dtype contract.
    assert torch.equal(
        full, blockwise_logprobs(logits, targets, vocab_block=BLOCK, form="direct")
    )
    assert full.dtype == torch.float32
    assert full.shape == (6,)


def test_logprobs_match_log_softmax_up_to_tree_rounding():
    logits = _logits(4, 5)
    targets = torch.randint(0, VOCAB, (4,), generator=torch.Generator().manual_seed(6))
    got = blockwise_logprobs(logits, targets, vocab_block=BLOCK, form="direct")
    ref = torch.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    # Different association orders in the denominator: equal to ~1e-6
    # relative, not bitwise — the leaf's tree is the contract, not torch's.
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    # bf16 logits are promoted exactly as torch would promote them.
    bf16 = blockwise_logprobs(
        logits.to(torch.bfloat16), targets, vocab_block=BLOCK, form="direct"
    )
    torch.testing.assert_close(
        bf16,
        torch.log_softmax(logits.to(torch.bfloat16).float(), dim=-1)
        .gather(1, targets.unsqueeze(1))
        .squeeze(1),
        rtol=1e-5,
        atol=1e-5,
    )
    assert torch.equal(
        blockwise_logprobs(
            logits, targets.to(torch.int32), vocab_block=BLOCK, form="direct"
        ),
        got,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("form", ["negative-cross-entropy", "direct"])
def test_logprobs_match_explicit_fp32_promotion(device, dtype, form):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(761)
    storage = torch.randn(8, 2 * BLOCK + 7, device=device, dtype=dtype)
    logits = storage[:, : 2 * BLOCK]
    logits[1].fill_(-0.0)
    logits[1, 7] = 0.0
    logits[2].fill_(0.0)
    logits[2, 7] = -0.0
    logits[3, 7] = float("inf")
    logits[4].fill_(float("-inf"))
    logits[5, 7] = float("nan")
    logits[6, 7] = logits[6, BLOCK + 7] = 100
    # Float64 must round before selection, including a negative value that
    # becomes -0.0 before a later +0.0 in the original FP32 maximum.
    logits[7].fill_(-1.0)
    logits[7, 0] = -1e-50
    logits[7, 1] = 0.0
    targets = torch.arange(8, device=device)
    before = logits.clone()
    expected = blockwise_logprobs(
        logits.float(), targets, vocab_block=BLOCK, form=form, override="torch"
    )
    actual = blockwise_logprobs(
        logits, targets, vocab_block=BLOCK, form=form, override="torch"
    )
    assert torch.equal(_bits(actual, torch.uint8), _bits(expected, torch.uint8))
    assert torch.equal(logits.contiguous().view(torch.uint8), before.view(torch.uint8))


def test_logprobs_refuse_misshaped_inputs():
    logits = _logits(2, 7)
    targets = torch.zeros(2, dtype=torch.int64)
    with pytest.raises(ValueError, match="multiple of vocab_block"):
        blockwise_logprobs(logits[:, :-1], targets, vocab_block=BLOCK, form="direct")
    with pytest.raises(ValueError, match="target_ids must have shape"):
        blockwise_logprobs(logits, targets[:1], vocab_block=BLOCK, form="direct")
    with pytest.raises(ValueError, match="int32 or int64"):
        blockwise_logprobs(logits, targets.float(), vocab_block=BLOCK, form="direct")
    with pytest.raises(ValueError, match=r"logits must be \[rows, vocab\]"):
        blockwise_logprobs(logits[0], targets[:1], vocab_block=BLOCK, form="direct")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("form", ["negative-cross-entropy", "direct"])
def test_logprob_form_controls_zero_sign(dtype, form):
    logits = torch.full((3, VOCAB), -1000.0, dtype=dtype)
    targets = torch.tensor([0, BLOCK, 1], dtype=torch.int64)
    logits[torch.arange(3), targets] = 0.0
    logits[2, 0] = 1.0
    actual = blockwise_logprobs(
        logits, targets, vocab_block=BLOCK, form=form, solution="torch"
    )
    expected_zero = -0.0 if form == "negative-cross-entropy" else 0.0
    assert torch.equal(
        actual[:2].view(torch.int32),
        torch.full((2,), expected_zero).view(torch.int32),
    )
    direct = blockwise_logprobs(
        logits, targets, vocab_block=BLOCK, form="direct", solution="torch"
    )
    assert actual[2] < 0
    assert torch.equal(actual[2:].view(torch.int32), direct[2:].view(torch.int32))
    with pytest.raises(ValueError, match="logprob form"):
        blockwise_logprobs(logits, targets, vocab_block=BLOCK, form="invalid")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rows", [0, 1, 33])
@pytest.mark.parametrize("blocks", [1, 5, 17])
@pytest.mark.parametrize("form", ["negative-cross-entropy", "direct"])
def test_logprobs_preserve_the_original_block_fold(device, rows, blocks, form):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    block = 1024
    torch.manual_seed(507)
    storage = torch.randn(rows, blocks * block + 7, device=device)
    logits = storage[:, : blocks * block]
    targets = torch.arange(rows, device=device) % (blocks * block)
    if rows:
        logits[0].fill_(-20.0)
        logits[0, :block] = 0.0
    if rows > 4:
        logits[1, 0] = float("nan")
        logits[2].fill_(-float("inf"))
        logits[3, 0] = float("inf")
        logits[4].fill_(-0.0)
    shifted = logits - logits.max(dim=-1).values[:, None]
    partials = torch_block_sumexp(shifted, block_size=block)
    # The reference keeps each FP32 addition as a separate Torch operation.
    total = partials[:, 0]
    for column in range(1, blocks):
        total = total + partials[:, column]
    target = shifted.gather(1, targets[:, None]).squeeze(1)
    normalizer = torch.log(total)
    expected = target - normalizer if form == "direct" else -(normalizer - target)
    actual = blockwise_logprobs(
        logits, targets, vocab_block=block, form=form, override="torch"
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("form", ["direct", "negative-cross-entropy"])
@pytest.mark.parametrize(
    "raw_feature,raw_signature", [(True, True), (False, True), (True, False)]
)
def test_raw_logit_capability_uses_selected_leaf(
    dtype, form, raw_feature, raw_signature
):
    registry = KernelRegistry.get()
    snapshot = registry.snapshot()
    signatures = format_signatures("shifted", "dense", {torch.float32})
    if raw_signature:
        signatures |= {
            format_signature(
                logits=dense_tensor_format(dtype),
                row_max=dense_tensor_format(torch.float32),
            )
        }
    features = {"batch_invariant"} | ({"row_max"} if raw_feature else set())
    try:

        @register_kernel(
            "sampling",
            "block_sumexp",
            name="test_raw_block_sumexp",
            solution="test_raw",
            features=features,
            signatures=signatures,
        )
        def raw_sumexp(logits, *, block_size, row_max=None):
            # The leaf's input contract must agree with its advertised capability.
            assert (row_max is not None) == (raw_feature and raw_signature)
            if row_max is not None:
                assert logits.dtype == dtype
                logits = logits.float() - row_max[:, None]
            return torch_block_sumexp(logits, block_size=block_size)

        torch.manual_seed(761)
        logits = torch.randn(4, 2 * 128 + 3, dtype=dtype)[:, :256]
        logits[1].fill_(-0.0)
        logits[1, 0] = 0.0
        logits[2].fill_(-torch.inf)
        logits[3, 9] = torch.nan
        ids = torch.tensor([1, 0, 7, 9])
        expected = blockwise_logprobs(
            logits, ids, vocab_block=128, form=form, override="torch"
        )
        for selection in (
            {"solution": "test_raw"},
            {"override": "test_raw_block_sumexp"},
        ):
            actual = blockwise_logprobs(
                logits, ids, vocab_block=128, form=form, **selection
            )
            assert torch.equal(_bits(actual, torch.int32), _bits(expected, torch.int32))
    finally:
        registry.restore(snapshot)


@pytest.mark.parametrize("block", [16384, 32768])
def test_blockwise_fold_warms_once_for_runtime_rows(device, block):
    from tokenspeed_kernel.ops.sampling.triton.full_vocab import _full_vocab_sum
    from utils import assert_no_triton_compile

    logits = torch.randn(9, VOCAB, device=device)
    ids = torch.zeros(9, dtype=torch.int64, device=device)
    blockwise_logprobs(
        logits[:1], ids[:1], vocab_block=block, form="direct", override="torch"
    )
    with assert_no_triton_compile(_full_vocab_sum):
        for rows in (2, 3, 9):
            blockwise_logprobs(
                logits[:rows],
                ids[:rows],
                vocab_block=block,
                form="direct",
                override="torch",
            )
