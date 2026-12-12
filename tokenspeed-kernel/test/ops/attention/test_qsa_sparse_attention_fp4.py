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

"""FP4 KV (block-16 E2M1 + E4M3 scales): quantize-store byte parity and the
QSA sparse attention that decodes it inline, against independent torch
references. Covers the split and direct kernel paths, masked rows, the
registry dispatch, and slot offsets past the int32 byte range.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.qsa import (
    torch_qsa_selected_attention,
)
from tokenspeed_kernel.numerics.torch.kvcache import (
    torch_dequantize_fp4_kv,
    torch_interleave_fp4_value_scales,
    torch_quantize_fp4_kv,
)
from tokenspeed_kernel.ops.attention.qsa import qsa_sparse_attention
from tokenspeed_kernel.ops.attention.qsa.triton import (
    _triton_qsa_sparse_attention_kernel,
    _triton_qsa_sparse_attention_merge_kernel,
    qwen4_exp_qsa_logical_indices,
    triton_qsa_sparse_attention,
)
from tokenspeed_kernel.ops.kvcache.triton import quantize_store_kv_fp4

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="FP4 KV kernels require CUDA or ROCm"
)

_SLOTS = 4096
_WIDTH = 2051


def _fp4_caches(num_kv_heads, head_dim, *, inline_scales, seed=0):
    """Random FP4 caches and their dequantized reference rows."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(
        (_SLOTS, num_kv_heads, head_dim), generator=generator, device="cuda"
    ).bfloat16()
    v = torch.randn_like(k)
    # Slot 0 holds NaN padding and must never be read as a valid slot; slot 1
    # stays the finite masked-read target (zero bytes decode to zero).
    k[0] = float("nan")
    v[0] = float("nan")
    k[1] = 0
    v[1] = 0
    k_payload, k_sf = torch_quantize_fp4_kv(k)
    v_payload, v_sf = torch_quantize_fp4_kv(v)
    reference = (
        torch_dequantize_fp4_kv(k_payload, k_sf),
        torch_dequantize_fp4_kv(v_payload, v_sf),
    )
    if inline_scales:
        k_payload = torch.cat((k_payload, k_sf), dim=-1)
        v_payload = torch.cat((v_payload, v_sf), dim=-1)
        k_sf = v_sf = None
    else:
        v_sf = torch_interleave_fp4_value_scales(v_sf)
    return (k_payload, v_payload, k_sf, v_sf), reference


def _empty_cache(slots, heads, head_dim, *, inline_scales):
    width = head_dim // 2 + (head_dim // 16 if inline_scales else 0)
    k = torch.empty(slots, heads, width, dtype=torch.uint8, device="cuda")
    v = torch.empty_like(k)
    k_sf = v_sf = None
    if not inline_scales:
        k_sf = torch.empty(slots, heads, head_dim // 16, dtype=k.dtype, device=k.device)
        v_sf = torch.empty_like(k_sf)
    return k, v, k_sf, v_sf


def _selected(rows, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    selected = torch.randint(
        2, _SLOTS, (rows, _WIDTH), generator=generator, device="cuda"
    )
    # Mask a tail of every row and leave the last row without valid slots.
    selected[:, _WIDTH - 300 :] = -1
    selected[:, 7] = 0
    selected[-1] = -1
    return selected.int()


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("inline_scales", [False, True], ids=["separate", "inline"])
def test_quantize_store_kv_fp4_matches_reference(
    head_dim: int, num_kv_heads: int, inline_scales: bool
) -> None:
    torch.manual_seed(3)
    tokens = 97
    k = torch.randn(tokens, num_kv_heads, head_dim, device="cuda").bfloat16()
    v = torch.randn_like(k)
    # Edge blocks: zeros, exact RNE ties, NaN and Inf amax, subnormal scales.
    k[0] = 0
    k[0, :, 1::2] = -0.0
    k[1, :, :16] = float("nan")
    k[2, :, 16:32] = float("inf")
    k[3] = (
        torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * (head_dim // 8))
        .bfloat16()
        .cuda()[:head_dim]
        * 2**-9
    )
    v[4] = k[3] * -1
    k_payload, k_sf = torch_quantize_fp4_kv(k)
    v_payload, v_sf = torch_quantize_fp4_kv(v)

    cache = _empty_cache(_SLOTS, num_kv_heads, head_dim, inline_scales=inline_scales)
    k_dst, v_dst, k_scales, v_scales = cache
    for plane in cache:
        if plane is not None:
            plane.zero_()
    loc = (torch.randperm(_SLOTS - 4, device="cuda")[:tokens] + 4).to(torch.int32)
    # A strided source view, as a QKV-split projection provides.
    k_storage = k.new_empty((tokens + 1, 2, num_kv_heads, head_dim))
    k_view = k_storage[:, 0]
    k_view[:tokens].copy_(k)
    k_view[-1].fill_(float("nan"))
    padded_v = torch.cat((v, torch.full_like(v[:1], float("nan"))))
    quantize_store_kv_fp4(
        k_view,
        padded_v,
        *cache,
        torch.cat((loc, loc.new_zeros(1))),
    )

    # Untouched slots and the null page keep their zero bytes.
    mask = torch.ones(_SLOTS, dtype=torch.bool, device="cuda")
    mask[loc.long()] = False
    assert not k_dst[mask].any() and not v_dst[mask].any()
    if inline_scales:
        assert torch.equal(k_dst[loc.long()], torch.cat((k_payload, k_sf), dim=-1))
        assert torch.equal(v_dst[loc.long()], torch.cat((v_payload, v_sf), dim=-1))
    else:
        assert torch.equal(k_dst[loc.long()], k_payload)
        assert torch.equal(v_dst[loc.long()], v_payload)
        assert torch.equal(k_scales[loc.long()], k_sf)
        assert not k_scales[mask].any()
        expected_v_scales = torch.zeros_like(v_scales)
        expected_v_scales[loc.long()] = v_sf
        assert torch.equal(
            v_scales, torch_interleave_fp4_value_scales(expected_v_scales)
        )


def test_quantize_store_kv_fp4_empty_batch() -> None:
    k_dst = torch.zeros(8, 1, 64, dtype=torch.uint8, device="cuda")
    empty = torch.empty(0, 1, 128, device="cuda", dtype=torch.bfloat16)
    quantize_store_kv_fp4(
        empty,
        empty,
        k_dst,
        k_dst.clone(),
        torch.zeros(8, 1, 8, dtype=torch.uint8, device="cuda"),
        torch.zeros(8, 1, 8, dtype=torch.uint8, device="cuda"),
        torch.empty(0, dtype=torch.int64, device="cuda"),
    )


@pytest.mark.parametrize("inline_scales", [False, True], ids=["separate", "inline"])
def test_quantize_store_kv_fp4_does_not_recompile_per_batch(inline_scales) -> None:
    from tokenspeed_kernel.ops.kvcache.triton import _quantize_store_kv_fp4_kernel
    from utils import assert_no_triton_compile

    head_dim, heads = 256, 2
    cache = _empty_cache(_SLOTS, heads, head_dim, inline_scales=inline_scales)

    def run(tokens):
        k = torch.randn(tokens, heads, head_dim, device="cuda").bfloat16()
        loc = torch.arange(tokens, device="cuda", dtype=torch.int64) + 2
        quantize_store_kv_fp4(k, torch.randn_like(k), *cache, loc)

    for tokens in (1, 16, 1024):
        run(tokens)
    with assert_no_triton_compile(_quantize_store_kv_fp4_kernel):
        for tokens in (2, 5, 17, 33, 1000):
            run(tokens)


@pytest.mark.parametrize("rows", [3, 600])
@pytest.mark.parametrize(("num_heads", "num_kv_heads"), [(12, 1), (24, 2)])
@pytest.mark.parametrize("inline_scales", [False, True], ids=["separate", "inline"])
def test_fp4_sparse_attention_matches_reference(
    rows, num_heads, num_kv_heads, inline_scales
) -> None:
    head_dim = 256
    (k, v, k_sf, v_sf), (k_deq, v_deq) = _fp4_caches(
        num_kv_heads, head_dim, inline_scales=inline_scales
    )
    selected = _selected(rows)
    q = torch.randn(rows, num_heads, head_dim, device="cuda").bfloat16()
    scale = head_dim**-0.5
    output = triton_qsa_sparse_attention(
        q,
        k,
        v,
        selected,
        scale=scale,
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        k_scale=k_sf,
        v_scale=v_sf,
    )
    check = min(rows, 16)
    expected = torch_qsa_selected_attention(
        q[-check:], k_deq, v_deq, selected[-check:], scale, 1.0, 1.0
    )
    torch.testing.assert_close(output[-check:], expected, atol=1e-2, rtol=1e-2)
    assert torch.all(output[-1] == 0)


@pytest.mark.parametrize("inline_scales", [False, True], ids=["separate", "inline"])
def test_fp4_sparse_attention_does_not_recompile_per_batch(inline_scales) -> None:
    from utils import assert_no_triton_compile

    head_dim = 256
    (k, v, k_sf, v_sf), _ = _fp4_caches(1, head_dim, inline_scales=inline_scales)

    def run(rows):
        q = torch.randn(rows, 12, head_dim, device="cuda").bfloat16()
        triton_qsa_sparse_attention(
            q,
            k,
            v,
            _selected(rows),
            scale=0.0625,
            max_seqlen_q=None,
            metadata_capacity_rows=None,
            k_scale=k_sf,
            v_scale=v_sf,
        )

    for rows in (1, 16, 1024):
        run(rows)
    with assert_no_triton_compile(
        _triton_qsa_sparse_attention_kernel,
        _triton_qsa_sparse_attention_merge_kernel,
    ):
        for rows in (2, 5, 17, 33, 1000):
            run(rows)


def test_fp4_single_slot_attention_returns_the_decoded_value_bytes() -> None:
    """One selected token per row: softmax over one score is 1, so the output
    is the decoded V row byte for byte, checking the inline decode exactly."""
    from tokenspeed_kernel.numerics.torch.kvcache import torch_dequantize_fp4_kv

    head_dim, heads, rows = 256, 2, 64
    slots = rows + 4
    generator = torch.Generator(device="cuda").manual_seed(7)
    # Scale bytes 0..126 exclude the E4M3 NaN encodings (0x7F, 0xFF).
    v_payload = torch.randint(
        0, 256, (slots, heads, head_dim // 2), generator=generator, device="cuda"
    ).to(torch.uint8)
    v_sf = torch.randint(
        0, 127, (slots, heads, head_dim // 16), generator=generator, device="cuda"
    ).to(torch.uint8)
    k_payload = torch.zeros_like(v_payload)
    k_sf = torch.zeros_like(v_sf)
    q = torch.randn(rows, 12, head_dim, generator=generator, device="cuda").bfloat16()
    selected = torch.arange(2, rows + 2, device="cuda", dtype=torch.int32).unsqueeze(1)
    output = triton_qsa_sparse_attention(
        q,
        k_payload,
        v_payload,
        selected,
        scale=head_dim**-0.5,
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        k_scale=k_sf,
        v_scale=torch_interleave_fp4_value_scales(v_sf),
    )
    expected = torch_dequantize_fp4_kv(v_payload[2 : rows + 2], v_sf[2 : rows + 2])
    expected = expected.repeat_interleave(q.shape[1] // heads, dim=1)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("inline_scales", [False, True], ids=["separate", "inline"])
def test_fp4_entry_dispatch_and_rejections(inline_scales) -> None:
    head_dim = 256
    (k_payload, v_payload, k_sf, v_sf), _ = _fp4_caches(
        1, head_dim, inline_scales=inline_scales
    )
    q = torch.randn(4, 12, head_dim, device="cuda").bfloat16()
    selected = _selected(4)
    kwargs = {
        "scale": head_dim**-0.5,
        "max_seqlen_q": 1,
        "metadata_capacity_rows": None,
        "override": None,
        "solution": None,
        "sparse_metadata": None,
    }
    output = qsa_sparse_attention(
        q, k_payload, v_payload, selected, k_scale=k_sf, v_scale=v_sf, **kwargs
    )
    direct = triton_qsa_sparse_attention(
        q,
        k_payload,
        v_payload,
        selected,
        scale=head_dim**-0.5,
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        k_scale=k_sf,
        v_scale=v_sf,
    )
    assert torch.equal(output, direct)
    # The cache width and the scale operands must describe the same layout.
    if inline_scales:
        k_sf = k_payload[..., head_dim // 2 :]
        v_sf = v_payload[..., head_dim // 2 :]
        mismatched_scales = (k_sf, v_sf)
    else:
        mismatched_scales = (None, None)
    with pytest.raises(ValueError, match="inline or separate scales"):
        qsa_sparse_attention(
            q,
            k_payload,
            v_payload,
            selected,
            k_scale=mismatched_scales[0],
            v_scale=mismatched_scales[1],
            **kwargs,
        )
    bf16_cache = torch.randn(_SLOTS, 1, head_dim, device="cuda").bfloat16()
    with pytest.raises(ValueError, match="FP4 KV cache"):
        qsa_sparse_attention(
            q, bf16_cache, bf16_cache, selected, k_scale=k_sf, v_scale=v_sf, **kwargs
        )


@pytest.mark.parametrize("inline_scales", [False, True], ids=["separate", "inline"])
def test_fp4_slot_offsets_beyond_int32_bytes(inline_scales) -> None:
    """Store and attend at slots whose byte offsets exceed 2^31.

    Give separate V scales the payload stride so all V scale layouts
    exercise reads and writes above the int32 range.
    """
    free, _ = torch.cuda.mem_get_info()
    if free < 8 * 1024**3:
        pytest.skip("needs 8 GiB of free device memory for the far-end cache")
    head_dim, heads = 256, 8
    head_bytes = head_dim // 2 + (head_dim // 16 if inline_scales else 0)
    row_bytes = heads * head_bytes
    far_slot = (1 << 31) // row_bytes + 17
    slots = (far_slot + 67) // 4 * 4
    k_dst, v_dst, k_sf, v_sf = _empty_cache(
        slots, heads, head_dim, inline_scales=inline_scales
    )
    if not inline_scales:
        v_sf = torch.empty((slots, row_bytes), dtype=torch.uint8, device="cuda")[
            :, : heads * (head_dim // 16)
        ].view_as(k_sf)
        k_sf[:4].zero_()
        v_sf[:4].zero_()
    k_dst[:4].zero_()
    v_dst[:4].zero_()
    tokens = 8
    k = torch.randn(tokens, heads, head_dim, device="cuda").bfloat16()
    v = torch.randn_like(k)
    loc = torch.arange(far_slot, far_slot + tokens, device="cuda", dtype=torch.int64)
    quantize_store_kv_fp4(k, v, k_dst, v_dst, k_sf, v_sf, loc)
    k_payload, k_scale = torch_quantize_fp4_kv(k)
    if inline_scales:
        assert torch.equal(k_dst[loc], torch.cat((k_payload, k_scale), dim=-1))
    else:
        assert torch.equal(k_dst[loc], k_payload)
        assert torch.equal(k_sf[loc], k_scale)

    q = torch.randn(tokens, 16, head_dim, device="cuda").bfloat16()
    selected = loc.unsqueeze(1).int()
    output = triton_qsa_sparse_attention(
        q,
        k_dst,
        v_dst,
        selected,
        scale=head_dim**-0.5,
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        k_scale=k_sf,
        v_scale=v_sf,
    )
    # The reference attends only the written rows, remapped to dense slots
    # (slot 0 is padding to the reference, so the rows start at 1).
    v_payload, v_scale = torch_quantize_fp4_kv(v)
    zero_row = torch.zeros(1, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    expected = torch_qsa_selected_attention(
        q,
        torch.cat((zero_row, torch_dequantize_fp4_kv(k_payload, k_scale))),
        torch.cat((zero_row, torch_dequantize_fp4_kv(v_payload, v_scale))),
        torch.arange(1, tokens + 1, device="cuda").unsqueeze(1).int(),
        head_dim**-0.5,
        1.0,
        1.0,
    )
    torch.testing.assert_close(output, expected, atol=1e-2, rtol=1e-2)


def test_qwen4_exp_qsa_logical_indices_packs_blocks_tail_and_count() -> None:
    """Block tokens, open-group causal tail, and trailing valid_count pack densely."""
    compress_ratio = 4
    block_topk = 4
    selected_blocks = torch.tensor(
        [
            [1, 0, -1, -1],
            [3, 1, 2, 0],
            [9, 2, 7, 0],
            [0, 1, 2, 3],
            [-1, -1, -1, -1],
            [2, -1, 5, 0],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    query_positions = torch.tensor(
        [9, 15, 42, -2, 0, 13], dtype=torch.int64, device="cuda"
    )
    expected = torch.tensor(
        [
            [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, 10],
            [12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, -1, -1, -1, 16],
            [36, 37, 38, 39, 8, 9, 10, 11, 28, 29, 30, 31, 0, 1, 2, 3, 40, 41, 42, 19],
            [-1] * 19 + [0],
            [0] + [-1] * 18 + [1],
            [8, 9, 10, 11] + [-1] * 8 + [12, 13] + [-1] * 5 + [14],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    actual = qwen4_exp_qsa_logical_indices(
        selected_blocks, query_positions, compress_ratio, enable_pdl=False
    )
    assert actual.dtype == torch.int32
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)

    # Non-contiguous outer row stride must produce identical output.
    padded = torch.full((6, 7), -9, dtype=torch.int32, device="cuda")
    padded[:, :block_topk] = selected_blocks
    strided_actual = qwen4_exp_qsa_logical_indices(
        padded[:, :block_topk], query_positions, compress_ratio, enable_pdl=False
    )
    assert torch.equal(strided_actual, expected)

    empty = qwen4_exp_qsa_logical_indices(
        selected_blocks[:0], query_positions[:0], compress_ratio, enable_pdl=False
    )
    assert empty.shape == (0, block_topk * compress_ratio + compress_ratio)
    assert empty.dtype == torch.int32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
