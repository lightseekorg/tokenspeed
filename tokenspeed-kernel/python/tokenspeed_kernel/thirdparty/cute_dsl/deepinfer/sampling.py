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

"""CuTe DSL sampling on Hopper and Blackwell. Only vocabulary and mode are static."""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Boolean, Float32, Int32, Int64
from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer._draw import draw_rows
from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer._filter import THREADS


@cute.jit
def _launch(
    logits: cute.Tensor,
    temperatures: cute.Tensor,
    top_ps: cute.Tensor,
    top_ks: cute.Tensor,
    max_gaps: cute.Tensor,
    seeds: cute.Tensor,
    positions: cute.Tensor,
    draft_probs,
    draft_ids,
    verify,
    probs: cute.Tensor,
    ids: cute.Tensor,
    accepted,
    eos: Int32,
    stream: CUstream,
):
    grid = (logits.shape[0], 1, 1)
    block = (THREADS, 1, 1)
    # Short rows use one slot per ID in vocabulary order. Padding to at
    # least one 8-element fragment per thread adds only zero-weight leaves.
    vocab = cutlass.const_expr(logits.shape[1])
    groups = cutlass.const_expr(
        2048 if vocab >= 8192 else max(2048, 1 << (vocab - 1).bit_length())
    )
    slots = cutlass.const_expr(1 << ((vocab - 1) // groups).bit_length())
    draw_rows(
        logits,
        temperatures,
        top_ps,
        top_ks,
        max_gaps,
        probs,
        seeds,
        positions,
        draft_probs,
        draft_ids,
        verify,
        ids,
        accepted,
        eos,
        groups,
        slots,
    ).launch(grid=grid, block=block, stream=stream)


@cache
def compile_sampling(device, vocab, verify):
    rows = cute.sym_int()

    def vector(dtype):
        return cute.runtime.make_fake_tensor(
            dtype, (rows,), (1,), assumed_align=max(dtype.width // 8, 1)
        )

    matrix = cute.runtime.make_fake_tensor(
        Float32, (rows, vocab), (vocab, 1), assumed_align=16 if vocab % 8192 == 0 else 4
    )
    flag = vector(Boolean)
    token = vector(Int32)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            _launch,
            matrix,
            vector(Float32),
            vector(Float32),
            token,
            vector(Float32),
            vector(Int64),
            vector(Int64),
            matrix if verify else None,
            token if verify else None,
            flag if verify else None,
            matrix,
            token,
            flag if verify else None,
            Int32(0),
            stream,
            options="--enable-tvm-ffi",
        )


def cute_dsl_deepinfer_sample(
    logits,
    temperatures,
    top_ps,
    top_ks,
    seeds,
    positions,
    *,
    draft_probs,
    draft_ids,
    verify,
    eos_token_id,
    max_gaps=None,
):
    """Return int32 token IDs, FP32 probabilities and optional acceptance.

    CuTe checks tensor geometry and types against the compiled signature.
    Active verification requires a positive integer weight at the proposed ID
    and normalized, finite, nonnegative draft probabilities. Both quantized
    row totals must be at most 3,000,000,000 for the signed pairing products.
    Ordinary and bonus rows never read a candidate. Optional FP32
    ``max_gaps`` bounds the logit gap per row for Min-P.
    """
    if (draft_probs is None) != (verify is None) or (draft_ids is None) != (
        verify is None
    ):
        raise ValueError("draft_probs, draft_ids and verify must be supplied together")
    rows, vocab = logits.shape
    if not 0 <= eos_token_id < vocab:
        raise ValueError("EOS must be in the output vocabulary")
    if vocab % 8192 == 0 and any(
        matrix is not None and matrix.data_ptr() % 16
        for matrix in (logits, draft_probs)
    ):
        raise ValueError("DeepInfer vector loads require 16-byte aligned rows")
    ids = logits.new_empty(rows, dtype=torch.int32)
    probs = torch.empty_like(logits)
    accepted = torch.empty_like(verify) if verify is not None else None
    if rows:
        compiled = compile_sampling(logits.device.index, vocab, verify is not None)
        if max_gaps is None:
            max_gaps = torch.full_like(temperatures, float("inf"))
        compiled(
            logits,
            temperatures,
            top_ps,
            top_ks,
            max_gaps,
            seeds,
            positions,
            draft_probs,
            draft_ids,
            verify,
            probs,
            ids,
            accepted,
            eos_token_id,
        )
    return ids, probs, accepted
