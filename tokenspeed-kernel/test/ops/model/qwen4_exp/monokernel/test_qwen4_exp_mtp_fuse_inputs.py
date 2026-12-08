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

"""The Qwen3.8-Flash-Next MTP draft input fusion (norms, linears and the stream add
in one launch) against the model's eager math."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import (
    qwen4_exp_mtp_fuse_inputs,
    select_qwen4_exp_mtp_fuse_inputs_kernel,
)
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel.triton import (
    MTP_FUSE_INPUTS_MAX_ROWS,
    _qwen4_exp_mtp_fuse_inputs_kernel,
)
from utils import assert_no_triton_compile

H, VOCAB, EPS = 2560, 1000, 1e-6

if not torch.cuda.is_available():
    pytest.skip("a GPU is required", allow_module_level=True)


def _operands(rows: int, seed: int):
    g = torch.Generator().manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).bfloat16().cuda()

    return dict(
        input_ids=torch.randint(0, VOCAB, (rows,), generator=g).int().cuda(),
        embedding=randn(VOCAB, H),
        hidden=randn(rows, 4 * H, scale=3.0),
        norm_embedding=randn(H, scale=0.1),
        norm_hidden=randn(4 * H, scale=0.1),
        fc_embedding=randn(H, H, scale=0.02),
        fc_hidden=randn(H, H, scale=0.02),
    )


def _norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Gemma RMSNorm in the eager reference's order: FP32 rows times rsqrt,
    times the FP32 1 + weight, one BF16 cast."""
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return (x * (1.0 + weight.float())).bfloat16()


def _reference(ops) -> torch.Tensor:
    """``Qwen4ExpForCausalLMNextN._fuse_inputs``."""
    embedded = torch.nn.functional.linear(
        _norm(ops["embedding"][ops["input_ids"].long()], ops["norm_embedding"]),
        ops["fc_embedding"],
    )
    hidden = _norm(ops["hidden"], ops["norm_hidden"]).unflatten(-1, (4, H))
    hidden = torch.nn.functional.linear(hidden, ops["fc_hidden"])
    return (hidden + embedded.unsqueeze(-2)).flatten(-2)


def _run(kernel, ops) -> torch.Tensor:
    out = torch.empty_like(ops["hidden"])
    qwen4_exp_mtp_fuse_inputs(kernel, **ops, eps=EPS, out=out)
    return out


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 6, 8, 9, 13, 16])
def test_mtp_fuse_inputs_matches_the_model_math(rows):
    kernel = select_qwen4_exp_mtp_fuse_inputs_kernel(MTP_FUSE_INPUTS_MAX_ROWS)
    ops = _operands(rows, rows)
    got, ref = _run(kernel, ops), _reference(ops)
    # Only the linears' FP32 summation order differs. A linear's output can
    # then round one BF16 step apart, and the add can cancel, so the bound is
    # one BF16 step (2**-8 relative) of the largest output, and few elements
    # differ at all.
    step = 2**-8 * ref.float().abs().max().item()
    torch.testing.assert_close(got.float(), ref.float(), rtol=0, atol=step)
    assert (got != ref).float().mean().item() < 1e-3


@pytest.mark.parametrize("rows", [4, 5, 8, 9, 14, 16])
def test_rows_equal_one_row_launches(rows):
    """Also across the two column widths: a one-row launch takes 16 columns
    a program, a launch past 8 rows 32."""
    kernel = select_qwen4_exp_mtp_fuse_inputs_kernel(MTP_FUSE_INPUTS_MAX_ROWS)
    ops = _operands(rows, 7)
    together = _run(kernel, ops)
    for r in range(rows):
        one = dict(ops, input_ids=ops["input_ids"][r : r + 1])
        one["hidden"] = ops["hidden"][r : r + 1]
        assert torch.equal(_run(kernel, one)[0], together[r])


def test_row_count_does_not_recompile():
    """The row counts share two binaries: a program owns one 4-row tile, the
    grid grows with the rows, and the column width changes once, past 8
    rows."""
    kernel = select_qwen4_exp_mtp_fuse_inputs_kernel(MTP_FUSE_INPUTS_MAX_ROWS)
    _run(kernel, _operands(1, 0))
    _run(kernel, _operands(9, 0))
    with assert_no_triton_compile(_qwen4_exp_mtp_fuse_inputs_kernel):
        for rows in range(2, MTP_FUSE_INPUTS_MAX_ROWS + 1):
            _run(kernel, _operands(rows, rows))


def test_binaries_hold_two_k_steps():
    """Both widths hold 2 K steps at once whatever depth the backend defaults
    to: at a depth of 3 the 32-column program's staged operands (264,192
    bytes) do not fit an NVIDIA block's shared memory."""
    kernel = select_qwen4_exp_mtp_fuse_inputs_kernel(MTP_FUSE_INPUTS_MAX_ROWS)
    _run(kernel, _operands(1, 0))
    _run(kernel, _operands(9, 0))
    binaries = [
        binary
        for cache in _qwen4_exp_mtp_fuse_inputs_kernel.device_caches.values()
        for binary in cache[0].values()
    ]
    assert len(binaries) >= 2
    assert {binary.metadata.num_stages for binary in binaries} == {2}


def test_hidden_size_must_fill_the_operand_runs():
    kernel = select_qwen4_exp_mtp_fuse_inputs_kernel(MTP_FUSE_INPUTS_MAX_ROWS)
    ops = _operands(1, 0)
    for name in ("embedding", "fc_embedding", "fc_hidden"):
        ops[name] = ops[name][..., : H - 32].contiguous()
    with pytest.raises(ValueError, match="runs of 512"):
        _run(kernel, ops)
