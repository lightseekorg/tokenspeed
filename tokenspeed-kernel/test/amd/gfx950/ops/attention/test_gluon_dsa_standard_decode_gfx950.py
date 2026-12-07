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

"""GFX950 standard-cache DSA decode scorer: balanced page runs over a GPU-sized grid.

The scorer splits the batch's pages, request after request, into one equal run
per program; a run may end inside a request or cross into the next one. These
tests check the scores of every row against an FP32 oracle over ragged batches
whose requests span several programs, that nothing is written past a row's
causal end, that the arithmetic does not depend on how pages are split over
programs, the far end of a plane past 2**31 bytes, and that per-batch values
never recompile the kernel.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD GFX950 is required for the standard-cache Gluon DSA decode scorer",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # isort: skip
    sparse_mla,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.standard_cache_logits import (  # isort: skip
    gluon_dsa_decode_topk_standard_gfx950,
)

_DEVICE = "cuda"
_PAGE_SIZE = 64
_HEAD_DIM = 128
_ROW_BYTES = _HEAD_DIM + 4
_PAGE_BYTES = _PAGE_SIZE * _ROW_BYTES
_TOPK = 2048


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device=_DEVICE)
    generator.manual_seed(seed)
    return generator


def _fill_pages(
    pages: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill ``[pages, >= _PAGE_BYTES]`` uint8 pages with FP8 keys and their
    FP32 scales (two decades apart); return the dequantized FP32 keys,
    ``[pages * _PAGE_SIZE, _HEAD_DIM]``, and the raw scales."""
    num_pages = pages.shape[0]
    keys = torch.randn(
        (num_pages * _PAGE_SIZE, _HEAD_DIM),
        device=_DEVICE,
        dtype=torch.float32,
        generator=generator,
    )
    keys *= torch.exp(
        2.3 * torch.rand((keys.shape[0], 1), device=_DEVICE, generator=generator)
    )
    scales = keys.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-10) / 448.0
    codes = (keys / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    pages[:, : _PAGE_SIZE * _HEAD_DIM] = codes.view(torch.uint8).reshape(num_pages, -1)
    pages[:, _PAGE_SIZE * _HEAD_DIM : _PAGE_BYTES] = (
        scales.reshape(num_pages, _PAGE_SIZE).contiguous().view(torch.uint8)
    )
    return codes.float() * scales, scales


def _query(
    tokens: int, heads: int, fp8: bool, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """BF16 queries, or E4M3 ones with per-(token, head) scales; plus the
    FP32 values the scorer multiplies."""
    values = torch.randn(
        (tokens, heads, _HEAD_DIM),
        device=_DEVICE,
        dtype=torch.float32,
        generator=generator,
    ).to(torch.bfloat16)
    if not fp8:
        return values, None, values.float()
    scales = values.float().abs().amax(dim=-1).clamp_min(1.0e-10) / 448.0
    codes = (values.float() / scales[..., None]).clamp(-448.0, 448.0)
    codes = codes.to(torch.float8_e4m3fn)
    return codes, scales.contiguous(), codes.float() * scales[..., None]


def _weights(tokens: int, heads: int, generator: torch.Generator) -> torch.Tensor:
    """Signed BF16 head weights in a row-padded view, like the fused projection."""
    backing = torch.empty((tokens, heads + 16), device=_DEVICE, dtype=torch.bfloat16)
    weights = backing[:, 16:]
    weights.copy_(
        torch.randn(
            (tokens, heads), device=_DEVICE, dtype=torch.float32, generator=generator
        )
    )
    return weights


def _block_table(
    seq_lens: list[int], width: int, num_pages: int, generator: torch.Generator
) -> torch.Tensor:
    """Distinct shuffled pages for each request's span, the rest of a
    ``width``-wide row left as page 0."""
    table = torch.zeros((len(seq_lens), width), device=_DEVICE, dtype=torch.int32)
    order = torch.randperm(num_pages, device=_DEVICE, generator=generator)
    used = 0
    for request, length in enumerate(seq_lens):
        pages = -(-length // _PAGE_SIZE)
        table[request, :pages] = order[used : used + pages].to(torch.int32)
        used += pages
    return table


def _expected_scores(
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    block_table: torch.Tensor,
    request: int,
    end: int,
    softmax_scale: float,
) -> torch.Tensor:
    positions = torch.arange(end, device=_DEVICE)
    slots = block_table[request, positions // _PAGE_SIZE].long() * _PAGE_SIZE + (
        positions % _PAGE_SIZE
    )
    head_scores = torch.relu(torch.einsum("hd,nd->hn", q, keys[slots]))
    terms = head_scores * weights.float()[:, None] * softmax_scale
    # The scores, and the magnitude every FP32 partial sum rounds against.
    product_sums = torch.einsum("hd,nd->hn", q.abs(), keys[slots].abs())
    magnitude = (product_sums * weights.float().abs()[:, None]).sum(0) * softmax_scale
    return terms.sum(0), magnitude


def _assert_scores(
    actual: torch.Tensor, expected: tuple[torch.Tensor, torch.Tensor]
) -> None:
    scores, magnitude = expected
    # FP32 sums of exact products: only the summation order differs.
    assert ((actual - scores).abs() <= 1.0e-5 * magnitude + 1.0e-30).all(), (
        (actual - scores).abs().max().item(),
        magnitude.max().item(),
    )


def _launch_scorer(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    weights: torch.Tensor,
    plane: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    logits: torch.Tensor,
    q_len: int,
    softmax_scale: float,
    *,
    programs: int,
) -> None:
    """Launch the scorer on ``programs`` programs with the launcher's tiles."""
    rows = sparse_mla._next_power_of_two(q_len)
    shape = sparse_mla._standard_decode_shape(rows, q_scales is not None)
    scale_arg = q_scales if q_scales is not None else weights
    gluon_dsa_decode_topk_standard_gfx950[(programs,)](
        q,
        scale_arg,
        plane.view(torch.float8_e4m3fn),
        plane.view(torch.float32),
        weights,
        seq_lens,
        block_table,
        logits,
        seq_lens.numel(),
        *q.stride(),
        *scale_arg.stride(),
        *weights.stride(),
        block_table.stride(0),
        logits.stride(0),
        softmax_scale,
        logits.shape[1],
        q_len,
        PAGE_SIZE=_PAGE_SIZE,
        PAGE_STRIDE_BYTES=(
            plane.stride(0) if plane.shape[1] != _ROW_BYTES else _PAGE_BYTES
        ),
        NUM_HEADS=q.shape[1],
        HEAD_DIM=_HEAD_DIM,
        ROWS=rows,
        WARPS_M=shape.warps_m,
        WARPS_N=shape.warps_n,
        NUM_STAGES=sparse_mla._STANDARD_DECODE_NUM_STAGES,
        RUN_PAGES=sparse_mla._STANDARD_DECODE_RUN_PAGES,
        BATCH_PAD=max(64, sparse_mla._next_power_of_two(seq_lens.numel())),
        Q_IS_FP8=q_scales is not None,
        USE_BUFFER_STORE=True,
        num_warps=shape.warps_m * shape.warps_n,
        waves_per_eu=shape.waves_per_eu,
    )


@pytest.mark.parametrize(
    ("q_len", "heads", "fp8"),
    (
        (1, 32, False),
        (2, 64, False),
        (4, 32, False),
        (4, 32, True),
        (6, 32, False),
        (8, 64, True),
    ),
)
def test_decode_scores_ragged_requests_split_over_programs(
    q_len: int, heads: int, fp8: bool
) -> None:
    generator = _generator(10 * q_len + heads + int(fp8))
    # Empty, under one page, short of top-k, page-aligned, and long requests;
    # 7 programs make runs end inside requests and cross into the next one.
    seq_lens_list = [0, 37, 1500, 4096, 9000 + q_len, 3]
    num_pages = sum(-(-n // _PAGE_SIZE) for n in seq_lens_list) + 5
    # Page-planar with a padded page stride.
    backing = torch.zeros(
        (num_pages, _PAGE_BYTES + 256), device=_DEVICE, dtype=torch.uint8
    )
    keys, _ = _fill_pages(backing[:, :_PAGE_BYTES], generator)
    plane = backing[:, :_PAGE_BYTES]
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    width = 200
    block_table = _block_table(seq_lens_list, width, num_pages, generator)
    tokens = len(seq_lens_list) * q_len
    q, q_scales, q_ref = _query(tokens, heads, fp8, generator)
    weights = _weights(tokens, heads, generator)
    softmax_scale = _HEAD_DIM**-0.5
    logits = torch.full(
        (tokens, width * _PAGE_SIZE), float("nan"), device=_DEVICE, dtype=torch.float32
    )

    _launch_scorer(
        q,
        q_scales,
        weights,
        plane,
        seq_lens,
        block_table,
        logits,
        q_len,
        softmax_scale,
        programs=7,
    )
    torch.cuda.synchronize()

    for request, length in enumerate(seq_lens_list):
        for j in range(q_len):
            row = request * q_len + j
            end = max(length - (q_len - 1) + j, 0)
            expected = _expected_scores(
                q_ref[row], weights[row], keys, block_table, request, end, softmax_scale
            )
            _assert_scores(logits[row, :end], expected)
            # Nothing past the row's causal end, not even its page's tail.
            assert logits[row, end:].isnan().all(), f"row {row} wrote past {end}"


def test_decode_scores_do_not_depend_on_the_program_count() -> None:
    generator = _generator(77)
    # One program's run spans more pages than its page-id buffer holds.
    seq_lens_list = [5000, 700, 40000]
    num_pages = sum(-(-n // _PAGE_SIZE) for n in seq_lens_list)
    plane = torch.zeros(
        (num_pages * _PAGE_SIZE, _ROW_BYTES), device=_DEVICE, dtype=torch.uint8
    )
    _fill_pages(plane.view(num_pages, _PAGE_BYTES), generator)
    seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
    block_table = _block_table(seq_lens_list, 700, num_pages, generator)
    q_len = 4
    q, _, _ = _query(len(seq_lens_list) * q_len, 32, False, generator)
    weights = _weights(q.shape[0], 32, generator)
    results = []
    for programs in (1, 5, 64, 512):
        logits = torch.zeros((q.shape[0], 700 * _PAGE_SIZE), device=_DEVICE)
        _launch_scorer(
            q,
            None,
            weights,
            plane,
            seq_lens,
            block_table,
            logits,
            q_len,
            0.0625,
            programs=programs,
        )
        results.append(logits)
    for other in results[1:]:
        assert torch.equal(results[0], other)


def test_decode_reads_pages_past_two_gigabytes() -> None:
    # The plane's last pages start past 2**31 bytes; only they are scored.
    generator = _generator(91)
    num_pages = (1 << 31) // _PAGE_BYTES + 3
    plane = torch.empty((num_pages, _PAGE_BYTES), device=_DEVICE, dtype=torch.uint8)
    far = plane[num_pages - 3 :]
    far_keys, _ = _fill_pages(far, generator)
    keys = torch.zeros((num_pages * _PAGE_SIZE, _HEAD_DIM), device=_DEVICE)
    keys[(num_pages - 3) * _PAGE_SIZE :] = far_keys
    seq_lens = torch.tensor([3 * _PAGE_SIZE - 5], device=_DEVICE, dtype=torch.int32)
    block_table = torch.tensor(
        [[num_pages - 1, num_pages - 3, num_pages - 2]],
        device=_DEVICE,
        dtype=torch.int32,
    )
    q, _, q_ref = _query(2, 32, False, generator)
    weights = _weights(2, 32, generator)
    logits = torch.full((2, 3 * _PAGE_SIZE), float("nan"), device=_DEVICE)

    _launch_scorer(
        q, None, weights, plane, seq_lens, block_table, logits, 2, 0.0625, programs=16
    )
    torch.cuda.synchronize()

    for j in range(2):
        end = 3 * _PAGE_SIZE - 5 - 1 + j
        expected = _expected_scores(
            q_ref[j], weights[j], keys, block_table, 0, end, 0.0625
        )
        _assert_scores(logits[j, :end], expected)


def test_decode_topk_does_not_recompile_across_batches() -> None:
    generator = _generator(5)
    num_pages = 600
    plane = torch.zeros(
        (num_pages * _PAGE_SIZE, _ROW_BYTES), device=_DEVICE, dtype=torch.uint8
    )
    _fill_pages(plane.view(num_pages, _PAGE_BYTES), generator)

    def invoke(seq_lens_list: list[int], q_len: int, width: int) -> None:
        seq_lens = torch.tensor(seq_lens_list, device=_DEVICE, dtype=torch.int32)
        block_table = _block_table(seq_lens_list, width, num_pages, generator)
        tokens = len(seq_lens_list) * q_len
        q, _, _ = _query(tokens, 32, False, generator)
        weights = _weights(tokens, 32, generator)
        sparse_mla.launch_gluon_dsa_decode_topk_standard_gfx950(
            q,
            weights,
            seq_lens,
            block_table,
            page_size=_PAGE_SIZE,
            topk=_TOPK,
            softmax_scale=0.0625,
            q_len_per_req=q_len,
            index_k_cache=plane,
            slot_order="selection",
        )

    invoke([3000, 70], 4, 100)
    with assert_no_triton_compile(gluon_dsa_decode_topk_standard_gfx950):
        # Request counts, lengths, table widths and q_len within one power of two.
        invoke([9000, 5, 1200, 64, 17], 3, 160)
        invoke([20000], 4, 333)
        invoke([1] * 40, 3, 7)
