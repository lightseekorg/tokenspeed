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

"""Tests that PDL-enabled kernels wait for upstream reads and writes.

Each must call ``gdc_wait()`` before it reads anything an upstream kernel
wrote, since ``launch_pdl=True`` lets its CTAs be scheduled before that
upstream kernel retires.

Most cases below race a synthetic slow producer against the kernel under
test on the same stream, with no host sync in between. Like the production
kernels, the producer releases its dependents at its start, then spins before
copying the real input over a poisoned buffer. The dependent therefore starts
while the producer is still spinning; only its own ``gdc_wait()``, which returns
after the producer has finished and its writes are visible, keeps it from
reading the poison. The RMHA workspace test also covers the reverse hazard:
a later decode can overwrite partials that the previous reduction still reads.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsa._triton.candidate_exchange import (
    rank_major_scores,
    select_through_threshold,
)
from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
    _launch_compact_bounded,
    gather_index_candidates,
    mask_index_scores,
)
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    _dsa_prefill_logits_fp8_kernel,
    combine_topk_weights,
    dsa_decode_topk_fp8,
    gather_index_k_workspace,
    local_topk_to_global_slots,
    mark_forced_initial_local_logits,
    prefill_topk_to_global_slots,
    quantize_index_query_weights,
)
from tokenspeed_kernel.ops.attention.dsa.triton import (
    triton_dsa_decode,
    triton_dsa_prefill,
    triton_dsa_prefill_dcp_records,
)
from tokenspeed_kernel.ops.attention.dsv41 import (
    cache_gather,
    compressor_pool,
    dspark_rows,
    dspark_workspace,
    global_rope_scatter,
    has_rmsnorm_quantize_fp8_group32_swa_scatter,
    index_key_norm_rope,
    index_key_norm_rope_scatter,
    index_query_rope_quant,
    rmsnorm_quantize_fp8_group32_swa_scatter,
    rope_pad_query,
    rope_quantize_fp8_grouped,
    snapshot_swa_prefix,
    swa_rope_scatter,
    verify_layout,
)
from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.indexer import (
    block_max_from_logits,
    clean_logits_and_block_max,
    gather_index_pages_with_invalid_flag,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    block_maxima_with_lengths,
    clean_logits,
    index_k_layernorm_scatter_and_pack_query,
    mask_invalid_pages,
    prepare_scores,
)
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg
from tokenspeed_kernel.ops.embedding.triton import mla_rope_set_kv_buffer_args
from tokenspeed_kernel.ops.kvcache.index_k_scale import index_k_scale_ue8m0
from tokenspeed_kernel.ops.kvcache.triton import (
    index_k_block_split_scatter,
    index_k_layernorm_fp8_scatter,
    index_k_layernorm_rope_fp8_scatter,
    index_k_layernorm_scatter,
    quantize_index_k_rows,
)
from tokenspeed_kernel.ops.kvcache.triton_cache_placement import virtual_slots_to_local
from tokenspeed_kernel.ops.moe._deep_gemm.mega_moe_stage import (
    stage_mxfp4_mega_moe_inputs,
)
from tokenspeed_kernel.ops.quantization.triton import (
    _quantize_fp8_group32_swizzled,
    triton_rmsnorm_fp8_group32_ue8m0,
)
from tokenspeed_kernel.ops.residual import normalized_dot_gate
from tokenspeed_kernel.ops.residual.triton import (
    mhc_pre_layer_norm_hc4,
    mhc_pre_mix_hc4,
    triton_mhc_post,
)
from tokenspeed_kernel.platform import pdl_enabled

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

DEVICE = "cuda"
# Longer than the host takes to launch the kernel under test after the
# producer, including its wrapper's allocations, so a kernel missing its wait
# starts while the producer still spins and reads the poison.
_DELAY_NS = 500_000


@pytest.fixture(autouse=True)
def _require_pdl():
    if not pdl_enabled():
        pytest.skip("PDL is not enabled on this platform")


# ---------------------------------------------------------------------------
# Synthetic slow producer: release dependents, delay, then publish real bytes.
# ---------------------------------------------------------------------------


@triton.jit
def _pdl_spin_wait_ns(delay_ns: tl.constexpr):
    # A self-contained PTX busy loop on %globaltimer (nanoseconds since boot).
    # Written entirely in inline asm so the compiler cannot hoist, skip, or
    # shorten it: there is no data dependency for it to optimize away.
    tl.inline_asm_elementwise(
        f"""
        {{
            .reg .u64 %t0, %t1, %delta;
            .reg .pred %spin;
            mov.u64 %t0, %globaltimer;
        spin_loop:
            mov.u64 %t1, %globaltimer;
            sub.u64 %delta, %t1, %t0;
            setp.lt.u64 %spin, %delta, {delay_ns};
            @%spin bra spin_loop;
            mov.s32 $0, 0;
        }}
        """,
        "=r",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _pdl_race_producer_kernel(
    src_ptr,
    dst_ptr,
    n_bytes,
    delay_ns: tl.constexpr,
    block: tl.constexpr,
):
    # The source comes from an ordinary kernel, so wait for it like any PDL
    # kernel, then let the kernel under test launch during the delay.
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    offs = pid * block + tl.arange(0, block)
    mask = offs < n_bytes
    _pdl_spin_wait_ns(delay_ns)
    values = tl.load(src_ptr + offs, mask=mask, other=0)
    tl.store(dst_ptr + offs, values, mask=mask)


def _poison_like(real: torch.Tensor) -> torch.Tensor:
    """A same-shape buffer whose raw bytes differ from ``real``'s values."""
    poisoned = torch.empty_like(real)
    poisoned.view(torch.uint8).fill_(0xAB)
    return poisoned


def _publish_with_delay(real: torch.Tensor, dst: torch.Tensor, delay_ns: int) -> None:
    """Copy ``real``'s bytes into ``dst`` after a delay.

    The next kernel can launch before the copy lands.
    """
    assert real.shape == dst.shape and real.dtype == dst.dtype
    assert real.is_contiguous() and dst.is_contiguous()
    src_bytes = real.view(torch.uint8).reshape(-1)
    dst_bytes = dst.view(torch.uint8).reshape(-1)
    n = src_bytes.numel()
    block = 1024
    grid = (triton.cdiv(n, block),)
    _pdl_race_producer_kernel[grid](
        src_bytes,
        dst_bytes,
        n,
        delay_ns,
        block,
        num_warps=4,
        launch_pdl=True,
    )


def _assert_tuples_close(actual, expected) -> None:
    if not isinstance(actual, tuple):
        actual = (actual,)
    if not isinstance(expected, tuple):
        expected = (expected,)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(
            a.view(torch.uint8), e.view(torch.uint8), rtol=0, atol=0
        )


# ---------------------------------------------------------------------------
# Representative subset of PDL-enabled kernels:
# (real tensor to race, run(raced) -> tuple).
# run() launches only the kernel under test, so nothing separates the producer
# from it.
# ---------------------------------------------------------------------------


def _case_mhc_post():
    torch.manual_seed(101)
    tokens, hidden = 32, 5120
    real = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=DEVICE)
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=DEVICE)
    post = torch.randn(tokens, 4, dtype=torch.float32, device=DEVICE)
    comb = torch.randn(tokens, 4, 4, dtype=torch.float32, device=DEVICE)

    def run(hidden_states):
        return (triton_mhc_post(hidden_states, residual, post, comb),)

    return real, run


def _case_mhc_pre_mix():
    torch.manual_seed(102)
    num_tokens, n_splits, hidden_size = 64, 1, 5120
    real = torch.randn(n_splits, num_tokens, 24, dtype=torch.float32, device=DEVICE)
    gemm_out_sqrsum = (
        torch.rand(n_splits, num_tokens, dtype=torch.float32, device=DEVICE) + 1.0
    )
    hc_scale = torch.rand(3, dtype=torch.float32, device=DEVICE) + 0.5
    hc_base = torch.randn(24, dtype=torch.float32, device=DEVICE)

    def run(gemm_out_mul):
        pre_mix = torch.empty(num_tokens, 4, dtype=torch.float32, device=DEVICE)
        post_mix = torch.empty(num_tokens, 4, dtype=torch.float32, device=DEVICE)
        comb_mix = torch.empty(num_tokens, 16, dtype=torch.float32, device=DEVICE)
        mhc_pre_mix_hc4(
            gemm_out_mul,
            gemm_out_sqrsum,
            hc_scale,
            hc_base,
            pre_mix,
            post_mix,
            comb_mix,
            hidden_size=hidden_size,
            rms_eps=1e-6,
            hc_eps=1e-5,
            sinkhorn_iters=3,
            n_splits=n_splits,
            num_tokens=num_tokens,
        )
        return (pre_mix, post_mix, comb_mix)

    return real, run


def _case_mhc_pre_layer_norm():
    torch.manual_seed(103)
    tokens, hidden = 32, 5120
    real = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=DEVICE)
    pre_mix = torch.rand(tokens, 4, dtype=torch.float32, device=DEVICE) + 0.1
    weight = torch.randn(hidden, dtype=torch.bfloat16, device=DEVICE)

    def run(residual):
        out = torch.empty(tokens, hidden, dtype=torch.bfloat16, device=DEVICE)
        mhc_pre_layer_norm_hc4(pre_mix, residual, weight, out, eps=1e-6)
        return (out,)

    return real, run


def _case_quantize_fp8_group32_swizzled():
    torch.manual_seed(105)
    rows, hidden = 128, 5120
    real = torch.randn(rows, hidden, dtype=torch.bfloat16, device=DEVICE)

    def run(x):
        return _quantize_fp8_group32_swizzled(x)

    return real, run


def _case_rmsnorm_fp8_group32_swizzled():
    torch.manual_seed(106)
    rows, hidden = 32, 1536
    real = torch.randn(rows, hidden, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(hidden, dtype=torch.bfloat16, device=DEVICE)

    def run(x):
        return triton_rmsnorm_fp8_group32_ue8m0(
            x, weight, 1e-6, scale_layout="swizzled", return_normalized=True
        )

    return real, run


def _case_rope_quantize_fp8_grouped():
    torch.manual_seed(107)
    # 37 tokens: programs past T (aligned to 4) only zero padding scale rows,
    # and they must wait too.
    tokens, heads = 37, 64
    real = torch.randn(tokens, heads, 512, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE) * 3
    angles = torch.arange(4096, device=DEVICE)[:, None].float() * torch.exp(
        -torch.arange(32, device=DEVICE).float() / 4
    )
    cache = torch.cat((angles.cos(), -angles.sin()), dim=-1)

    def run(values):
        codes, scales = rope_quantize_fp8_grouped(values, positions, cache, 8)
        return (codes, scales.contiguous())

    return real, run


def _case_stage_mxfp4_mega_moe_inputs():
    torch.manual_seed(108)
    tokens, hidden, top_k = 64, 5120, 6
    real = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=DEVICE)
    weights = torch.rand(tokens, top_k, dtype=torch.float32, device=DEVICE)
    ids = torch.randint(0, 384, (tokens, top_k), dtype=torch.int32, device=DEVICE)

    def run(hidden_states):
        out = (
            torch.empty(tokens, hidden, dtype=torch.float8_e4m3fn, device=DEVICE),
            torch.empty(tokens, hidden // 128, dtype=torch.int32, device=DEVICE),
            torch.empty(tokens, top_k, dtype=torch.int64, device=DEVICE),
            torch.empty(tokens, top_k, dtype=torch.float32, device=DEVICE),
        )
        stage_mxfp4_mega_moe_inputs(hidden_states, weights, ids, *out, None, None, None)
        return out

    return real, run


def _dsv41_cos_sin_cache(rotary_dim: int = 64) -> torch.Tensor:
    """Return a synthetic RoPE cosine/sine table for DSV4.1 race cases."""
    angles = torch.arange(4096, device=DEVICE)[:, None].float() * torch.exp(
        -torch.arange(rotary_dim // 2, device=DEVICE).float() / 4
    )
    return torch.cat((angles.cos(), -angles.sin()), dim=-1)


def _case_dsv41_index_key_norm_rope():
    torch.manual_seed(109)
    tokens = 32
    real = torch.randn(tokens, 128, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(128, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE) * 3
    cache = _dsv41_cos_sin_cache()

    def run(values):
        return (index_key_norm_rope(values, weight, positions, cache, 1e-6),)

    return real, run


def _case_dsv41_index_key_norm_rope_scatter():
    torch.manual_seed(110)
    tokens = 64
    real = torch.randn(tokens, 128, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(128, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE)
    slots = torch.arange(tokens, dtype=torch.int32, device=DEVICE)
    cache = _dsv41_cos_sin_cache()

    def run(values):
        field = torch.empty(1, 64, 68, dtype=torch.uint8, device=DEVICE)
        index_key_norm_rope_scatter(
            values, weight, positions, cache, 1e-6, field, slots
        )
        return (field,)

    return real, run


def _case_dsv41_index_query_rope_quant():
    torch.manual_seed(111)
    tokens, heads = 16, 64
    real = torch.randn(tokens, heads, 128, dtype=torch.bfloat16, device=DEVICE)
    head_weights = torch.randn(tokens, heads, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE) * 2
    cache = _dsv41_cos_sin_cache()

    def run(query):
        (codes, scales), scaled_weights = index_query_rope_quant(
            query, head_weights, positions, cache, 0.25, torch.float32
        )
        return (codes, scales, scaled_weights)

    return real, run


def _case_dsv41_global_rope_scatter():
    torch.manual_seed(112)
    tokens = 64
    real = torch.randn(tokens, 512, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE)
    slots = torch.arange(tokens, dtype=torch.int32, device=DEVICE)
    cache = _dsv41_cos_sin_cache()

    def run(values):
        field = torch.empty(1, 64, 288, dtype=torch.uint8, device=DEVICE)
        global_rope_scatter(values, positions, cache, field, slots)
        return (field,)

    return real, run


def _case_dsv41_swa_rope_scatter():
    torch.manual_seed(113)
    tokens = 64
    real = torch.randn(tokens, 512, dtype=torch.bfloat16, device=DEVICE)
    norm_weight = torch.randn(512, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE)
    slots = torch.arange(64, 128, dtype=torch.int32, device=DEVICE)
    cache = _dsv41_cos_sin_cache()

    def run(values):
        field = torch.empty(2, 64, 528, dtype=torch.uint8, device=DEVICE)
        out = torch.empty(tokens, 512, dtype=torch.bfloat16, device=DEVICE)
        swa_rope_scatter(
            values, positions, cache, field, slots, "swa", out, norm_weight, 1e-6
        )
        return (out, field[1].contiguous())

    return real, run


def _case_dsv41_rmsnorm_quantize_fp8_group32_swa_scatter():
    torch.manual_seed(115)
    tokens = 64
    real = torch.randn(tokens, 1280 + 512, dtype=torch.bfloat16, device=DEVICE)
    if not has_rmsnorm_quantize_fp8_group32_swa_scatter(real[:, :1280]):
        pytest.skip("fused q-norm + SWA scatter kernel is not registered here")
    q_weight = torch.randn(1280, dtype=torch.bfloat16, device=DEVICE)
    swa_weight = torch.randn(512, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE)
    slots = torch.arange(64, 128, dtype=torch.int32, device=DEVICE)
    cache = _dsv41_cos_sin_cache()

    def run(qkv):
        qr, swa = qkv.split((1280, 512), dim=-1)
        field = torch.empty(2, 64, 528, dtype=torch.uint8, device=DEVICE)
        norm, codes, scales = rmsnorm_quantize_fp8_group32_swa_scatter(
            qr,
            q_weight,
            1e-6,
            "packed",
            True,
            swa,
            positions,
            cache,
            field,
            slots,
            "swa",
            swa_weight,
            1e-6,
            None,
        )
        return (norm, codes, scales.contiguous(), field[1].contiguous())

    return real, run


def _case_dsv41_compressor_pool():
    torch.manual_seed(114)
    tokens = 32
    real = torch.randn(tokens, 512, dtype=torch.float32, device=DEVICE)
    scores = torch.randn(tokens, 512, dtype=torch.float32, device=DEVICE)
    previous = torch.arange(-1, tokens - 1, dtype=torch.int32, device=DEVICE)
    tail = torch.randn(4, 2, 2, 512, dtype=torch.float32, device=DEVICE)
    tail_slots = torch.full((tokens,), 2, dtype=torch.int32, device=DEVICE)
    active = torch.ones(tokens, dtype=torch.bool, device=DEVICE)
    norm_weight = torch.randn(512, dtype=torch.bfloat16, device=DEVICE)

    def run(content):
        out = torch.empty(tokens, 512, dtype=torch.bfloat16, device=DEVICE)
        compressor_pool(
            content, scores, previous, tail, tail_slots, active, out, norm_weight, 1e-6
        )
        return (out,)

    return real, run


def _case_dsv41_dspark_rows():
    torch.manual_seed(115)
    tokens = 32
    real = torch.randn(tokens, 512, dtype=torch.bfloat16, device=DEVICE)
    norm_weight = torch.randn(512, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE)
    cache = _dsv41_cos_sin_cache()

    def run(values):
        out = torch.empty(tokens, 512, dtype=torch.bfloat16, device=DEVICE)
        dspark_rows(values, norm_weight, 1e-6, positions, cache, None, None, out)
        return (out,)

    return real, run


def _case_dsv41_dspark_workspace():
    """Returns a PDL race case for the DSpark current-block kernel."""
    torch.manual_seed(116)
    batch, block_size = 2, 6
    # Empty history skips _dspark_workspace_kernel so
    # _dspark_workspace_current_kernel runs directly after the slow producer.
    real = torch.randn(batch * block_size, 512, dtype=torch.bfloat16, device=DEVICE)
    norm_weight = torch.randn(512, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(batch * block_size, device=DEVICE)
    cache = _dsv41_cos_sin_cache()
    window = torch.randn(2, 64, 512, dtype=torch.bfloat16, device=DEVICE)
    page = torch.empty((batch, 0), dtype=torch.int64, device=DEVICE)
    row = torch.empty((batch, 0), dtype=torch.int64, device=DEVICE)

    def run(values):
        out = dspark_workspace(
            values, norm_weight, 1e-6, positions, cache, window, page, row, block_size
        )
        return (out,)

    return real, run


def _case_dsv41_dspark_workspace_history():
    """Returns a PDL race case for the DSpark history-copy kernel."""
    torch.manual_seed(122)
    batch, history, block_size = 2, 8, 6
    values = torch.randn(batch * block_size, 512, dtype=torch.bfloat16, device=DEVICE)
    norm_weight = torch.randn(512, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(batch * block_size, device=DEVICE)
    cache = _dsv41_cos_sin_cache()
    real = torch.randn(2, 64, 512, dtype=torch.bfloat16, device=DEVICE)
    page = torch.ones(batch, history, dtype=torch.int64, device=DEVICE)
    row = (
        torch.arange(history, dtype=torch.int64, device=DEVICE)
        .unsqueeze(0)
        .expand(batch, -1)
        .contiguous()
    )

    def run(window):
        out = dspark_workspace(
            values, norm_weight, 1e-6, positions, cache, window, page, row, block_size
        )
        return (out,)

    return real, run


def _case_dsv41_rope_pad_query():
    torch.manual_seed(117)
    tokens, heads = 16, 48
    real = torch.randn(tokens, heads, 512, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.arange(tokens, device=DEVICE)
    cache = _dsv41_cos_sin_cache()

    def run(values):
        return (rope_pad_query(values, positions, cache, None),)

    return real, run


def _case_dsv41_clean_logits():
    torch.manual_seed(118)
    rows, width = 8, 1024
    real = torch.randn(rows, width, dtype=torch.float32, device=DEVICE)
    lengths = torch.full((rows,), 517, dtype=torch.int32, device=DEVICE)
    table = (
        torch.arange(16, dtype=torch.int32, device=DEVICE)
        .remainder(3)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )

    def run(values):
        return (clean_logits(values, lengths, table, 3, width, 64),)

    return real, run


def _case_dsv41_clean_logits_block_max():
    torch.manual_seed(119)
    rows, width = 8, 1024
    real = torch.randn(rows, width, dtype=torch.float32, device=DEVICE)
    lengths = torch.full((rows,), 517, dtype=torch.int32, device=DEVICE)
    table = (
        torch.arange(16, dtype=torch.int32, device=DEVICE)
        .remainder(3)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )

    def run(values):
        return clean_logits_and_block_max(values, lengths, table, 3, width, 64, 512)

    return real, run


def _case_dsv41_block_max_from_logits():
    torch.manual_seed(122)
    rows, width = 8, 1024
    real = torch.randn(rows, width, dtype=torch.bfloat16, device=DEVICE)
    lengths = torch.full((rows,), 517, dtype=torch.int32, device=DEVICE)

    def run(values):
        return block_max_from_logits(values, lengths, width, 512)

    return real, run


def _case_dsv41_gather_index_pages():
    torch.manual_seed(123)
    real = torch.randint(0, 256, (4, 4352), dtype=torch.uint8, device=DEVICE)
    pages = torch.tensor([0, 2, -1, 3, 1], dtype=torch.int32, device=DEVICE)

    def run(cache):
        return tuple(
            t.reshape(1) if t.ndim == 0 else t
            for t in gather_index_pages_with_invalid_flag(cache, pages, 64)
        )

    return real, run


def _case_dsv41_mask_invalid_pages():
    torch.manual_seed(124)
    rows, width = 8, 1024
    real = torch.randn(rows, width, dtype=torch.bfloat16, device=DEVICE)
    lengths = torch.full((rows,), 700, dtype=torch.int32, device=DEVICE)
    history = torch.arange(16, dtype=torch.int32, device=DEVICE)
    history[3] = -1
    starts = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    flag = torch.ones((), dtype=torch.int32, device=DEVICE)

    def run(values):
        return (mask_invalid_pages(values, lengths, history, starts, 16, 64, flag),)

    return real, run


def _case_dsv41_cache_gather_global():
    torch.manual_seed(125)
    real = torch.randint(0, 256, (4, 64, 288), dtype=torch.uint8, device=DEVICE)
    slots = torch.tensor([0, 17, 64, 129, -1, 255], dtype=torch.int64, device=DEVICE)

    def run(cache):
        return (cache_gather(cache, slots, "global", None),)

    return real, run


def _case_dsv41_cache_gather_swa():
    torch.manual_seed(126)
    real = torch.randint(0, 256, (4, 64, 528), dtype=torch.uint8, device=DEVICE)
    slots = torch.tensor([0, 17, 64, 129, -1, 255], dtype=torch.int64, device=DEVICE)

    def run(cache):
        return (cache_gather(cache, slots, "swa", None),)

    return real, run


def _case_dsv41_snapshot_swa_prefix():
    torch.manual_seed(128)
    real = torch.randint(0, 256, (4, 64, 528), dtype=torch.uint8, device=DEVICE)
    slots = torch.tensor([0, 17, 64, 129, -1, 255], dtype=torch.int64, device=DEVICE)
    workspace = torch.empty((len(slots), 512), dtype=torch.bfloat16, device=DEVICE)
    descriptor = torch.tensor(
        [slots.data_ptr(), workspace.data_ptr(), len(slots), len(slots), 0, 0],
        dtype=torch.int64,
        device=DEVICE,
    )

    def run(cache):
        _ = slots
        snapshot_swa_prefix(cache, descriptor, "swa")
        return (workspace.clone(),)

    return real, run


def _case_dsv41_prepare_dense():
    torch.manual_seed(129)
    rows, width = 8, 4160
    real = torch.randn((rows, width), dtype=torch.bfloat16, device=DEVICE)
    lengths = torch.tensor(
        [0, 17, 512, 2048, 2049, 3000, 4159, 4160], dtype=torch.int32, device=DEVICE
    )

    def run(logits):
        return prepare_scores(logits, lengths, 1, 512, False)

    return real, run


def _case_normalized_dot_gate():
    torch.manual_seed(127)
    rows, hc, dim = 16, 4, 512
    residual = torch.randn(rows, hc, dim, dtype=torch.bfloat16, device=DEVICE)
    real = torch.randn(rows, (hc + 1) * dim, dtype=torch.bfloat16, device=DEVICE)
    qw = torch.randn(hc, dim, dtype=torch.bfloat16, device=DEVICE)
    kw = torch.randn(hc, dim, dtype=torch.bfloat16, device=DEVICE)
    mask = torch.arange(rows, device=DEVICE) % 3 != 0

    def run(kv):
        return (normalized_dot_gate(residual, kv, qw, kw, mask, 1e-20),)

    return real, run


def _case_dsv41_block_maxima():
    torch.manual_seed(120)
    rows, width = 8, 1024
    real = torch.randn(rows, width, dtype=torch.float32, device=DEVICE)
    lengths = torch.full((rows,), 517, dtype=torch.int32, device=DEVICE)

    def run(values):
        return block_maxima_with_lengths(values, lengths)

    return real, run


def _case_dsv41_verify_layout():
    torch.manual_seed(121)
    bs, draft_width, capacity = 16, 5, 48
    real = torch.randn(bs, draft_width, dtype=torch.float32, device=DEVICE)

    def run(scores):
        rows_out = torch.empty(capacity, dtype=torch.int64, device=DEVICE)
        indptr_out = torch.empty(bs + 1, dtype=torch.int64, device=DEVICE)
        counts_out = torch.empty(bs, dtype=torch.int64, device=DEVICE)
        valid_out = torch.empty((), dtype=torch.bool, device=DEVICE)
        verify_layout(
            scores,
            query_capacity=capacity,
            rows_out=rows_out,
            indptr_out=indptr_out,
            counts_out=counts_out,
            valid_out=valid_out,
            latest_scores=None,
            request_slots=None,
            active_count=None,
        )
        return (rows_out, indptr_out, counts_out, valid_out)

    return real, run


def _case_dsa_mark_forced_initial_local_logits():
    torch.manual_seed(201)
    rows, cols = 8, 512
    # Race logits itself: mark_forced_initial_local_logits mutates logits in
    # place without any intervening fill kernel, and leaves non-forced columns
    # equal to the raced input while overwriting forced columns with +inf.
    real = torch.randn(rows, cols, dtype=torch.float32, device=DEVICE)
    causal_lens = torch.randint(32, cols, (rows,), dtype=torch.int32, device=DEVICE)

    def run(logits):
        mark_forced_initial_local_logits(
            logits, causal_lens, initial_tokens=8, local_tokens=16
        )
        return (logits,)

    return real, run


def _case_dsa_local_topk_to_global_slots():
    torch.manual_seed(202)
    rows, topk, pages, page_size = 8, 64, 16, 64
    real = torch.randint(
        0, pages * page_size, (rows, topk), dtype=torch.int32, device=DEVICE
    )
    block_table = torch.arange(rows * pages, dtype=torch.int32, device=DEVICE).reshape(
        rows, pages
    )
    seq_lens = torch.full((rows,), pages * page_size, dtype=torch.int32, device=DEVICE)

    def run(local_offsets):
        return local_topk_to_global_slots(
            local_topk_offsets=local_offsets,
            block_table=block_table,
            block_size=page_size,
            seq_lens=seq_lens,
        )

    return real, run


def _case_dsa_prefill_topk_to_global_slots():
    torch.manual_seed(203)
    rows, topk, total_slots = 8, 48, 256
    real = torch.randint(0, total_slots, (rows, topk), dtype=torch.int32, device=DEVICE)
    kv_workspace_slots = torch.arange(total_slots, dtype=torch.int64, device=DEVICE) * 3
    row_starts = torch.zeros(rows, dtype=torch.int32, device=DEVICE)

    def run(positions):
        return (
            prefill_topk_to_global_slots(
                positions=positions,
                row_starts=row_starts,
                kv_workspace_slots=kv_workspace_slots,
            ),
        )

    return real, run


def _case_dsa_prefill_topk_to_paged_slots():
    torch.manual_seed(204)
    rows, topk, pages, page_size = 8, 64, 8, 64
    real = torch.randint(
        0, pages * page_size, (rows, topk), dtype=torch.int32, device=DEVICE
    )
    kv_workspace_slots = torch.arange(
        pages * page_size, dtype=torch.int64, device=DEVICE
    )
    page_table = torch.arange(rows * pages, dtype=torch.int32, device=DEVICE).reshape(
        rows, pages
    )
    row_starts = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    row_requests = torch.arange(rows, dtype=torch.int32, device=DEVICE)

    def run(positions):
        return (
            prefill_topk_to_global_slots(
                positions=positions,
                kv_workspace_slots=kv_workspace_slots,
                page_table=page_table,
                page_size=page_size,
                row_starts=row_starts,
                row_requests=row_requests,
            ),
        )

    return real, run


def _case_dsa_gather_index_k_workspace():
    torch.manual_seed(205)
    num_pages, page_size, code_bytes = 8, 64, 64
    real = torch.randint(
        0,
        255,
        (num_pages, page_size * (code_bytes + 4)),
        dtype=torch.uint8,
        device=DEVICE,
    )
    slots = torch.arange(128, dtype=torch.int32, device=DEVICE) * 3

    def run(pages):
        return gather_index_k_workspace(
            pages, slots, page_size=page_size, code_bytes=code_bytes
        )

    return real, run


def _case_dsa_quantize_index_query_weights():
    torch.manual_seed(206)
    tokens, heads, dim = 16, 32, 128
    real = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)
    weights = torch.randn(tokens, heads, dtype=torch.float32, device=DEVICE)

    def run(q):
        return quantize_index_query_weights(q, weights, 0.125)

    return real, run


def _case_dsa_combine_topk_weights():
    torch.manual_seed(207)
    tokens, heads = 32, 32
    real = torch.randn(tokens, heads, dtype=torch.bfloat16, device=DEVICE)
    q_scale = torch.rand(tokens * heads, dtype=torch.float32, device=DEVICE) + 0.1

    def run(weights):
        return (combine_topk_weights(weights, q_scale, 0.25),)

    return real, run


def _case_dsa_decode_topk_fp8():
    torch.manual_seed(208)
    tokens, heads, dim, page_size, pages, topk = 4, 8, 128, 64, 4, 64
    real = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)
    weights = torch.randn(tokens, heads, dtype=torch.float32, device=DEVICE)
    index_k_cache = torch.zeros(
        pages, page_size * (dim + 4), dtype=torch.uint8, device=DEVICE
    )
    keys = torch.randn(pages * page_size, dim, dtype=torch.bfloat16, device=DEVICE)
    ln_w = torch.ones(dim, dtype=torch.bfloat16, device=DEVICE)
    ln_b = torch.zeros(dim, dtype=torch.bfloat16, device=DEVICE)
    index_k_layernorm_fp8_scatter(
        index_k_cache,
        keys,
        ln_w,
        ln_b,
        torch.arange(pages * page_size, dtype=torch.int32, device=DEVICE),
        eps=1e-6,
        page_size=page_size,
        group_size=128,
        write_mask=None,
    )
    seq_lens = torch.full(
        (tokens,), pages * page_size, dtype=torch.int32, device=DEVICE
    )
    block_table = (
        torch.arange(pages, dtype=torch.int32, device=DEVICE)
        .unsqueeze(0)
        .expand(tokens, -1)
        .contiguous()
    )

    def run(q):
        return dsa_decode_topk_fp8(
            q,
            index_k_cache,
            weights,
            seq_lens,
            block_table,
            page_size=page_size,
            topk=topk,
            softmax_scale=0.125,
        )

    return real, run


def _case_dsa_prefill_logits_fp8():
    torch.manual_seed(209)
    tokens, heads, dim, page_size, pages = 4, 8, 128, 64, 4
    real = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)
    weights = torch.randn(tokens, heads, dtype=torch.float32, device=DEVICE)
    index_k_cache = torch.zeros(
        pages, page_size * (dim + 4), dtype=torch.uint8, device=DEVICE
    )
    keys = torch.randn(pages * page_size, dim, dtype=torch.bfloat16, device=DEVICE)
    ln_w = torch.ones(dim, dtype=torch.bfloat16, device=DEVICE)
    ln_b = torch.zeros(dim, dtype=torch.bfloat16, device=DEVICE)
    index_k_layernorm_fp8_scatter(
        index_k_cache,
        keys,
        ln_w,
        ln_b,
        torch.arange(pages * page_size, dtype=torch.int32, device=DEVICE),
        eps=1e-6,
        page_size=page_size,
        group_size=128,
        write_mask=None,
    )
    kv_workspace_slots = torch.arange(
        pages * page_size, dtype=torch.int64, device=DEVICE
    )
    row_starts = torch.zeros(tokens, dtype=torch.int32, device=DEVICE)
    row_ends = torch.full(
        (tokens,), pages * page_size, dtype=torch.int32, device=DEVICE
    )
    seq_len_sum = pages * page_size
    row_bytes = dim + 4
    page_stride_bytes = page_size * row_bytes
    ue8m0 = index_k_scale_ue8m0()

    def run(q):
        logits = torch.empty((tokens, seq_len_sum), dtype=torch.float32, device=DEVICE)
        _dsa_prefill_logits_fp8_kernel[(tokens, triton.cdiv(seq_len_sum, 64))](
            q,
            index_k_cache.view(torch.float8_e4m3fn),
            index_k_cache.view(torch.int32),
            weights,
            kv_workspace_slots,
            row_starts,
            row_ends,
            logits,
            logits.stride(0),
            seq_len_sum=seq_len_sum,
            page_size=page_size,
            row_bytes=row_bytes,
            page_stride_bytes=page_stride_bytes,
            num_heads=heads,
            head_dim=dim,
            UE8M0=ue8m0,
            num_groups=dim // 128,
            softmax_scale=0.125,
            BLOCK_N=64,
            BLOCK_D=64,
            ENABLE_PDL=True,
            num_warps=4,
            num_stages=1,
            launch_pdl=True,
        )
        return (logits,)

    return real, run


def _case_dsa_virtual_slots():
    slots = torch.arange(4096, device=DEVICE, dtype=torch.int32)

    def run(source):
        return virtual_slots_to_local(
            source, rows_per_page=64, virtual_block_count=64, degree=4, rank=2
        )

    return slots, run


def _case_dsa_compact_index_pages_bounded():
    torch.manual_seed(211)
    rows, cols, out_cols, page_size = 8, 16, 8, 64
    # Positive pages fill every output slot, so _launch_compact_bounded runs
    # right after the delayed producer with no intervening zero-fill kernel.
    real = torch.randint(1, 64, (rows, cols), dtype=torch.int32, device=DEVICE)
    requests = torch.arange(rows, dtype=torch.int32, device=DEVICE)
    causal_lens = torch.full(
        (rows,), cols * page_size, dtype=torch.int32, device=DEVICE
    )

    def run(table):
        pages = torch.empty((rows, out_cols), dtype=torch.int32, device=DEVICE)
        positions = torch.empty_like(pages)
        lengths = torch.empty((rows, 1), dtype=torch.int32, device=DEVICE)
        overflow = torch.empty(rows, dtype=torch.int32, device=DEVICE)
        _launch_compact_bounded(
            table,
            requests,
            causal_lens,
            page_size,
            pages,
            positions,
            lengths,
            overflow,
            query_group_size=1,
        )
        return (pages, positions, lengths, overflow)

    return real, run


def _case_dsa_mask_index_scores():
    torch.manual_seed(212)
    rows, cols, page_size = 8, 8, 64
    width = cols * page_size
    real = torch.randn(rows, width, dtype=torch.float32, device=DEVICE)
    positions = (
        torch.arange(cols, dtype=torch.int32, device=DEVICE)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.full((rows,), width - 17, dtype=torch.int32, device=DEVICE)
    causal_lens = torch.full((rows,), width, dtype=torch.int32, device=DEVICE)

    def run(logits):
        mask_index_scores(
            logits,
            positions,
            lengths,
            causal_lens,
            page_size,
            initial_tokens=8,
            local_tokens=16,
            mask_tail=True,
        )
        return (logits,)

    return real, run


def _case_dsa_gather_index_candidates():
    torch.manual_seed(213)
    rows, cols, page_size, topk = 8, 8, 64, 64
    width = cols * page_size
    real = torch.randn(rows, width, dtype=torch.float32, device=DEVICE)
    offsets = torch.randint(0, width, (rows, topk), dtype=torch.int32, device=DEVICE)
    positions = (
        torch.arange(cols, dtype=torch.int32, device=DEVICE)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.full((rows,), width, dtype=torch.int32, device=DEVICE)

    def run(logits):
        pos, scores = gather_index_candidates(
            offsets, logits, positions, page_size, lengths=lengths
        )
        return (pos.contiguous(), scores.contiguous())

    return real, run


def _case_dsa_rank_major_scores():
    torch.manual_seed(214)
    degree, rows, width = 4, 8, 64
    positions = torch.randint(
        0, 1024, (degree, rows, width), dtype=torch.int32, device=DEVICE
    )
    scores = torch.randn(degree, rows, width, dtype=torch.float32, device=DEVICE)
    real = torch.stack((positions, scores.view(torch.int32)), dim=-1).contiguous()

    def run(records):
        return (rank_major_scores(records),)

    return real, run


def _case_dsa_select_through_threshold():
    torch.manual_seed(215)
    degree, rows, width, topk = 4, 8, 64, 64
    positions = torch.randint(
        0, 1024, (degree, rows, width), dtype=torch.int32, device=DEVICE
    )
    scores_f = torch.randn(degree, rows, width, dtype=torch.float32, device=DEVICE)
    real = torch.stack((positions, scores_f.view(torch.int32)), dim=-1).contiguous()
    scores = rank_major_scores(real)
    order = torch.topk(scores, topk, dim=-1).indices

    def run(records):
        return select_through_threshold(records, scores, order, topk=topk)

    return real, run


def _case_dsa_triton_dense_decode():
    torch.manual_seed(216)
    tokens, heads, kv_lora_rank, rope_dim, topk = 4, 16, 512, 64, 512
    dim = kv_lora_rank + rope_dim
    pages, page_size = 16, 64
    real = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)
    kv_cache = torch.randn(pages, page_size, dim, dtype=torch.bfloat16, device=DEVICE)
    topk_slots = torch.randint(
        0, pages * page_size, (tokens, topk), dtype=torch.int32, device=DEVICE
    )
    topk_lens = torch.full((tokens,), topk, dtype=torch.int32, device=DEVICE)

    def run(q):
        return (
            triton_dsa_decode(
                q=q,
                kv_cache=kv_cache,
                sparse_kv_cache=None,
                topk_slots=topk_slots,
                topk_lens=topk_lens,
                max_seqlen_k=pages * page_size,
                qk_nope_head_dim=128,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=rope_dim,
                softmax_scale=0.125,
                page_size=page_size,
                enable_pdl=True,
            ),
        )

    return real, run


def _case_dsa_triton_packed_prefill():
    torch.manual_seed(217)
    tokens, heads, kv_lora_rank, rope_dim, topk = 4, 16, 512, 64, 512
    dim = kv_lora_rank + rope_dim
    row_bytes = kv_lora_rank + (kv_lora_rank // 128) * 4 + rope_dim * 2
    num_slots = 512
    real = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)
    packed_kv = torch.zeros(num_slots, row_bytes, dtype=torch.uint8, device=DEVICE)
    packed_kv[:, :kv_lora_rank].copy_(
        torch.randn(num_slots, kv_lora_rank, dtype=torch.bfloat16, device=DEVICE)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    packed_kv[:, kv_lora_rank : kv_lora_rank + 16].view(torch.float32).fill_(0.5)
    packed_kv[:, kv_lora_rank + 16 :].view(torch.bfloat16).normal_()
    topk_slots = torch.randint(
        0, num_slots, (tokens, topk), dtype=torch.int32, device=DEVICE
    )
    topk_lens = torch.full((tokens,), topk, dtype=torch.int32, device=DEVICE)

    def run(q):
        return (
            triton_dsa_prefill(
                q=q,
                kv_cache=None,
                sparse_kv_cache=packed_kv,
                topk_slots=topk_slots,
                topk_lens=topk_lens,
                max_seqlen_k=num_slots,
                qk_nope_head_dim=128,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=rope_dim,
                softmax_scale=0.125,
                page_size=64,
                enable_pdl=True,
            ),
        )

    return real, run


def _case_dsa_triton_dcp_records():
    torch.manual_seed(218)
    degree, tokens, group_heads, kv_lora_rank, rope_dim, topk = (
        2,
        128,
        32,
        512,
        64,
        512,
    )
    dim = kv_lora_rank + rope_dim
    pages, page_size = 16, 64
    real = torch.randn(
        degree, tokens, group_heads, dim, dtype=torch.bfloat16, device=DEVICE
    )
    kv_cache = torch.randn(pages, page_size, dim, dtype=torch.bfloat16, device=DEVICE)
    topk_slots = torch.randint(
        0, pages * page_size, (tokens, topk), dtype=torch.int32, device=DEVICE
    )
    topk_lens = torch.full((tokens,), topk, dtype=torch.int32, device=DEVICE)

    def run(q):
        return (
            triton_dsa_prefill_dcp_records(
                q=q,
                kv_cache=kv_cache,
                topk_slots=topk_slots,
                topk_lens=topk_lens,
                qk_nope_head_dim=128,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=rope_dim,
                softmax_scale=0.125,
                page_size=page_size,
            ),
        )

    return real, run


def _case_dsa_cute_dsl_owned_selection():
    owned_selection = pytest.importorskip(
        "tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection"
    )
    torch.manual_seed(219)
    ranks, rows, topk, pages, page_size = 4, 8, 512, 16, 64
    real = torch.randn(ranks, rows, topk, dtype=torch.float32, device=DEVICE)
    positions = torch.randint(
        0, pages * page_size, (rows, topk), dtype=torch.int32, device=DEVICE
    )
    local_page_table = torch.arange(
        rows * pages, dtype=torch.int32, device=DEVICE
    ).reshape(rows, pages)
    query_requests = torch.arange(rows, dtype=torch.int32, device=DEVICE)

    def run(scores):
        out = torch.empty(rows, topk, dtype=torch.int32, device=DEVICE)
        lens_out = torch.empty(rows, dtype=torch.int32, device=DEVICE)
        return owned_selection.cute_dsl_select_owned_from_gathered(
            scores,
            positions,
            local_page_table,
            query_requests,
            rank=1,
            topk=topk,
            page_size=page_size,
            out=out,
            lens_out=lens_out,
        )

    return real, run


def _case_dsa_cute_dsl_deep_select():
    deep_select = pytest.importorskip(
        "tokenspeed_kernel.ops.attention.dsa._cute_dsl.deep_select"
    )
    torch.manual_seed(220)
    rows, width, topk = 8, 1024, 512
    real = torch.randn(rows, width, dtype=torch.float32, device=DEVICE)
    ends = torch.full((rows,), width, dtype=torch.int32, device=DEVICE)

    def run(scores):
        return deep_select.deepselect_topk(
            scores, ends, topk, capacity=512, cluster_size=1
        )

    return real, run


def _case_dsa_cute_dsl_deep_select_cluster():
    deep_select = pytest.importorskip(
        "tokenspeed_kernel.ops.attention.dsa._cute_dsl.deep_select"
    )
    torch.manual_seed(228)
    rows, width, topk = 4, 32768, 512
    real = torch.randn(rows, width, dtype=torch.float32, device=DEVICE)
    ends = torch.full((rows,), width, dtype=torch.int32, device=DEVICE)

    def run(scores):
        return deep_select.deepselect_topk(
            scores, ends, topk, capacity=512, cluster_size=2
        )

    return real, run


def _case_dsa_index_k_write_pack_query():
    torch.manual_seed(221)
    tokens, heads, dim, page_size = 64, 32, 128, 64
    real = torch.randn(tokens, dim, dtype=torch.bfloat16, device=DEVICE)
    q = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)
    ln_w = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    ln_b = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    loc = torch.arange(tokens, dtype=torch.int32, device=DEVICE)
    weights = torch.randn(tokens, heads, dtype=torch.float32, device=DEVICE)

    def run(index_k):
        buf = torch.empty(1, page_size * 68, dtype=torch.uint8, device=DEVICE)
        weights_out = torch.empty(tokens, heads, dtype=torch.float32, device=DEVICE)
        data, scales = index_k_layernorm_scatter_and_pack_query(
            buf,
            index_k,
            ln_w,
            ln_b,
            loc,
            q,
            eps=1e-6,
            page_size=page_size,
            write_mask=None,
            query_weights=weights,
            weights_out=weights_out,
            softmax_scale=0.125,
        )
        return (buf, data, scales, weights_out)

    return real, run


def _case_dsa_index_k_write_pack_query_mla():
    torch.manual_seed(227)
    tokens, heads, q_heads, dim, page_size = 64, 32, 16, 128, 64
    real = torch.randn(tokens, dim, dtype=torch.bfloat16, device=DEVICE)
    q = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)
    ln_w = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    ln_b = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    loc = torch.arange(tokens, dtype=torch.int32, device=DEVICE)
    weights = torch.randn(tokens, heads, dtype=torch.float32, device=DEVICE)
    q_pe = torch.randn(tokens, q_heads, 64, dtype=torch.bfloat16, device=DEVICE)
    latent = torch.randn(tokens, 1, 576, dtype=torch.bfloat16, device=DEVICE)
    kv_slots = torch.arange(tokens, dtype=torch.int64, device=DEVICE)

    def run(index_k):
        buf = torch.empty(1, page_size * 68, dtype=torch.uint8, device=DEVICE)
        weights_out = torch.empty(tokens, heads, dtype=torch.float32, device=DEVICE)
        kv_buffer = torch.empty(1, page_size, 576, dtype=torch.bfloat16, device=DEVICE)
        q_out_rope = torch.empty(
            tokens, q_heads, 64, dtype=torch.bfloat16, device=DEVICE
        )
        mla_rope = mla_rope_set_kv_buffer_args(
            positions=kv_slots,
            q_rope=q_pe,
            k_rope=latent[..., 512:],
            cos_sin_cache=None,
            is_neox=False,
            fused_mla_set_kv_buffer_arg=FusedMLASetKVBufferArg(
                k_nope=latent[..., :512],
                kv_buffer=kv_buffer,
                cache_loc=kv_slots,
                q_nope=None,
                sanitize=False,
                write_mask=None,
            ),
            q_rope_out=q_out_rope,
        )
        data, scales = index_k_layernorm_scatter_and_pack_query(
            buf,
            index_k,
            ln_w,
            ln_b,
            loc,
            q,
            eps=1e-6,
            page_size=page_size,
            write_mask=None,
            query_weights=weights,
            weights_out=weights_out,
            softmax_scale=0.125,
            mla_rope=mla_rope,
        )
        return (buf, data, scales, weights_out, kv_buffer, q_out_rope)

    return real, run


def _case_kvcache_index_k_block_split_scatter():
    torch.manual_seed(222)
    tokens, dim, page_size = 64, 128, 64
    real = torch.randn(tokens, dim, dtype=torch.bfloat16, device=DEVICE).to(
        torch.float8_e4m3fn
    )
    scales = torch.rand(tokens, 1, dtype=torch.float32, device=DEVICE) + 0.1
    loc = torch.arange(tokens, dtype=torch.int32, device=DEVICE)

    def run(k_fp8):
        buf = torch.empty(1, page_size * (dim + 4), dtype=torch.uint8, device=DEVICE)
        index_k_block_split_scatter(
            buf,
            k_fp8,
            scales,
            loc,
            page_size=page_size,
            head_dim=dim,
            group_size=128,
            write_mask=None,
        )
        return (buf,)

    return real, run


def _case_kvcache_index_k_layernorm_scatter():
    torch.manual_seed(223)
    tokens, dim = 64, 128
    real = torch.randn(tokens, dim, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    bias = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    loc = torch.arange(tokens, dtype=torch.int32, device=DEVICE)

    def run(index_k):
        buf = torch.empty(tokens, dim, dtype=torch.bfloat16, device=DEVICE)
        index_k_layernorm_scatter(
            buf, index_k, weight, bias, loc, eps=1e-6, write_mask=None
        )
        return (buf,)

    return real, run


def _case_kvcache_index_k_layernorm_fp8_scatter():
    torch.manual_seed(224)
    tokens, dim, page_size = 64, 128, 64
    real = torch.randn(tokens, dim, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    bias = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    loc = torch.arange(tokens, dtype=torch.int32, device=DEVICE)

    def run(index_k):
        buf = torch.empty(1, page_size * (dim + 4), dtype=torch.uint8, device=DEVICE)
        index_k_layernorm_fp8_scatter(
            buf,
            index_k,
            weight,
            bias,
            loc,
            eps=1e-6,
            page_size=page_size,
            group_size=128,
            write_mask=None,
        )
        return (buf,)

    return real, run


def _case_kvcache_quantize_index_k_rows():
    torch.manual_seed(225)
    tokens, dim = 32, 128
    real = torch.randn(tokens, dim, dtype=torch.bfloat16, device=DEVICE)

    def run(index_k):
        return quantize_index_k_rows(index_k, group_size=128)

    return real, run


def _case_kvcache_index_k_layernorm_rope_fp8_scatter():
    torch.manual_seed(226)
    tokens, heads, dim, page_size = 64, 8, 128, 64
    real = torch.randn(tokens, dim, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    bias = torch.randn(dim, dtype=torch.bfloat16, device=DEVICE)
    loc = torch.arange(tokens, dtype=torch.int32, device=DEVICE)
    positions = torch.arange(tokens, dtype=torch.int64, device=DEVICE)
    cache = _dsv41_cos_sin_cache(64)
    query = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device=DEVICE)

    def run(index_k):
        buf = torch.empty(1, page_size * (dim + 4), dtype=torch.uint8, device=DEVICE)
        query_out = torch.empty_like(query)
        index_k_layernorm_rope_fp8_scatter(
            buf,
            index_k,
            weight,
            bias,
            loc,
            eps=1e-6,
            page_size=page_size,
            group_size=128,
            write_mask=None,
            positions=positions,
            cos_sin_cache=cache,
            is_neox=True,
            query=query,
            query_out=query_out,
        )
        return (buf, query_out[..., :64].contiguous())

    return real, run


def _case_dsa_trtllm_cutedsl_schedule():
    from tokenspeed_kernel import platform as ts_platform

    if not (
        ts_platform.ArchVersion(10, 0)
        <= ts_platform.current_platform().arch_version
        <= ts_platform.ArchVersion(10, 7)
    ):
        pytest.skip("requires Blackwell/Rubin")
    from tokenspeed_kernel.thirdparty.cute_dsl import paged_mqa_logits as paged_mqa

    torch.manual_seed(229)
    real = torch.tensor(
        [1024, 512, 2048, 777, 0, 128, 3000, 64], dtype=torch.int32, device=DEVICE
    )
    arch = f"sm_{ts_platform.current_platform().arch_version.major}{ts_platform.current_platform().arch_version.minor}a"
    num_sms = ts_platform.current_platform().sm_count

    def run(seq_lens):
        return (
            paged_mqa.compute_paged_mqa_schedule(
                seq_lens,
                num_sms=num_sms,
                num_atoms=1,
                next_n_atom=6,
                skip_scoring_up_to=0,
                enable_pdl=True,
                arch=arch,
            ),
        )

    return real, run


def _case_dsa_trtllm_cutedsl_fp4_mqa_logits():
    from tokenspeed_kernel import platform as ts_platform

    if not (
        ts_platform.ArchVersion(10, 0)
        <= ts_platform.current_platform().arch_version
        <= ts_platform.ArchVersion(10, 7)
    ):
        pytest.skip("requires Blackwell/Rubin")
    from tokenspeed_kernel.thirdparty.cute_dsl import paged_mqa_logits as paged_mqa

    torch.manual_seed(230)
    reqs, q_len, heads, npages = 4, 6, 32, 8
    pool = reqs * npages
    real = torch.randint(
        0, 255, (reqs * q_len, heads, 64), dtype=torch.uint8, device=DEVICE
    )
    q_sf = torch.full(
        (reqs * q_len, heads), 0x7F7F7F7F, dtype=torch.int32, device=DEVICE
    )
    kv_pages = torch.cat(
        [
            torch.randint(0, 255, (pool, 64 * 64), dtype=torch.uint8, device=DEVICE),
            torch.full((pool, 64 * 4), 0x7F, dtype=torch.uint8, device=DEVICE),
        ],
        dim=1,
    ).contiguous()
    weights = torch.randn(reqs * q_len, heads, dtype=torch.bfloat16, device=DEVICE)
    bt = torch.arange(pool, dtype=torch.int32, device=DEVICE).view(reqs, npages)
    sl = torch.full((reqs,), npages * 64, dtype=torch.int32, device=DEVICE)
    arch = f"sm_{ts_platform.current_platform().arch_version.major}{ts_platform.current_platform().arch_version.minor}a"
    num_sms = ts_platform.current_platform().sm_count
    sched = paged_mqa.compute_paged_mqa_schedule(
        sl,
        num_sms=num_sms,
        num_atoms=1,
        next_n_atom=q_len,
        skip_scoring_up_to=0,
        enable_pdl=True,
        arch=arch,
    )

    def run(q_codes):
        return (
            paged_mqa.fp4_paged_mqa_logits(
                q_codes,
                q_sf,
                kv_pages,
                weights,
                bt,
                sl,
                page_size=64,
                q_len_per_req=q_len,
                max_seq_len=npages * 64,
                logits_dtype=torch.bfloat16,
                num_sms=num_sms,
                enable_pdl=True,
                arch=arch,
                schedule_meta=sched,
                num_atoms=1,
            ),
        )

    return real, run


def _case_dsa_trtllm_cutedsl_fp8_mqa_logits():
    from tokenspeed_kernel import platform as ts_platform

    if not (
        ts_platform.ArchVersion(10, 0)
        <= ts_platform.current_platform().arch_version
        <= ts_platform.ArchVersion(10, 7)
    ):
        pytest.skip("requires Blackwell/Rubin")
    from tokenspeed_kernel.thirdparty.cute_dsl import paged_mqa_logits as paged_mqa

    torch.manual_seed(231)
    reqs, q_len, heads, npages = 4, 6, 32, 8
    pool = reqs * npages
    real = torch.randn(
        reqs * q_len, heads, 128, dtype=torch.bfloat16, device=DEVICE
    ).to(torch.float8_e4m3fn)
    kv_pages = torch.cat(
        [
            torch.randint(0, 255, (pool, 64 * 128), dtype=torch.uint8, device=DEVICE),
            torch.full((pool, 64 * 4), 0x7F, dtype=torch.uint8, device=DEVICE),
        ],
        dim=1,
    ).contiguous()
    weights = torch.randn(reqs * q_len, heads, dtype=torch.bfloat16, device=DEVICE)
    bt = torch.arange(pool, dtype=torch.int32, device=DEVICE).view(reqs, npages)
    sl = torch.full((reqs,), npages * 64, dtype=torch.int32, device=DEVICE)
    arch = f"sm_{ts_platform.current_platform().arch_version.major}{ts_platform.current_platform().arch_version.minor}a"
    num_sms = ts_platform.current_platform().sm_count
    sched = paged_mqa.compute_paged_mqa_schedule(
        sl,
        num_sms=num_sms,
        num_atoms=1,
        next_n_atom=q_len,
        skip_scoring_up_to=0,
        enable_pdl=True,
        arch=arch,
    )

    def run(q_fp8):
        return (
            paged_mqa.fp8_paged_mqa_logits(
                q_fp8,
                kv_pages,
                weights,
                bt,
                sl,
                page_size=64,
                q_len_per_req=q_len,
                max_seq_len=npages * 64,
                logits_dtype=torch.bfloat16,
                kv_scale_is_ue8m0=True,
                num_sms=num_sms,
                enable_pdl=True,
                arch=arch,
                schedule_meta=sched,
            ),
        )

    return real, run


_CASES = {
    "mhc_post_hc4": _case_mhc_post,
    "mhc_pre_mix_hc4": _case_mhc_pre_mix,
    "mhc_pre_layer_norm_hc4": _case_mhc_pre_layer_norm,
    "normalized_dot_gate": _case_normalized_dot_gate,
    "fp8_group32_ue8m0_quantize_swizzled": _case_quantize_fp8_group32_swizzled,
    "rmsnorm_fp8_group32_ue8m0": _case_rmsnorm_fp8_group32_swizzled,
    "dsv41_rope_quantize_fp8_grouped": _case_rope_quantize_fp8_grouped,
    "stage_mxfp4_mega_moe_inputs": _case_stage_mxfp4_mega_moe_inputs,
    "dsv41_index_key_norm_rope": _case_dsv41_index_key_norm_rope,
    "dsv41_index_key_norm_rope_scatter": _case_dsv41_index_key_norm_rope_scatter,
    "dsv41_index_query_rope_quant": _case_dsv41_index_query_rope_quant,
    "dsv41_global_rope_scatter": _case_dsv41_global_rope_scatter,
    "dsv41_swa_rope_scatter": _case_dsv41_swa_rope_scatter,
    "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter": (
        _case_dsv41_rmsnorm_quantize_fp8_group32_swa_scatter
    ),
    "dsv41_compressor_pool": _case_dsv41_compressor_pool,
    "dsv41_dspark_rows": _case_dsv41_dspark_rows,
    "dsv41_dspark_workspace": _case_dsv41_dspark_workspace,
    "dsv41_dspark_workspace_history": _case_dsv41_dspark_workspace_history,
    "dsv41_rope_pad_query": _case_dsv41_rope_pad_query,
    "dsv41_clean_logits": _case_dsv41_clean_logits,
    "dsv41_clean_logits_block_max": _case_dsv41_clean_logits_block_max,
    "dsv41_block_max_from_logits": _case_dsv41_block_max_from_logits,
    "dsv41_gather_index_pages": _case_dsv41_gather_index_pages,
    "dsv41_mask_invalid_pages": _case_dsv41_mask_invalid_pages,
    "dsv41_cache_gather_global": _case_dsv41_cache_gather_global,
    "dsv41_cache_gather_swa": _case_dsv41_cache_gather_swa,
    "dsv41_snapshot_swa_prefix": _case_dsv41_snapshot_swa_prefix,
    "dsv41_prepare_dense": _case_dsv41_prepare_dense,
    "dsv41_block_maxima": _case_dsv41_block_maxima,
    "dsv41_verify_layout": _case_dsv41_verify_layout,
    "dsa_mark_forced_initial_local_logits": _case_dsa_mark_forced_initial_local_logits,
    "dsa_local_topk_to_global_slots": _case_dsa_local_topk_to_global_slots,
    "dsa_prefill_topk_to_global_slots": _case_dsa_prefill_topk_to_global_slots,
    "dsa_prefill_topk_to_paged_slots": _case_dsa_prefill_topk_to_paged_slots,
    "dsa_gather_index_k_workspace": _case_dsa_gather_index_k_workspace,
    "dsa_quantize_index_query_weights": _case_dsa_quantize_index_query_weights,
    "dsa_combine_topk_weights": _case_dsa_combine_topk_weights,
    "dsa_decode_topk_fp8": _case_dsa_decode_topk_fp8,
    "dsa_prefill_logits_fp8": _case_dsa_prefill_logits_fp8,
    "dsa_virtual_slots": _case_dsa_virtual_slots,
    "dsa_compact_index_pages_bounded": _case_dsa_compact_index_pages_bounded,
    "dsa_mask_index_scores": _case_dsa_mask_index_scores,
    "dsa_gather_index_candidates": _case_dsa_gather_index_candidates,
    "dsa_rank_major_scores": _case_dsa_rank_major_scores,
    "dsa_select_through_threshold": _case_dsa_select_through_threshold,
    "dsa_triton_dense_decode": _case_dsa_triton_dense_decode,
    "dsa_triton_packed_prefill": _case_dsa_triton_packed_prefill,
    "dsa_triton_dcp_records": _case_dsa_triton_dcp_records,
    "dsa_cute_dsl_owned_selection": _case_dsa_cute_dsl_owned_selection,
    "dsa_cute_dsl_deep_select": _case_dsa_cute_dsl_deep_select,
    "dsa_cute_dsl_deep_select_cluster": _case_dsa_cute_dsl_deep_select_cluster,
    "dsa_trtllm_cutedsl_schedule": _case_dsa_trtllm_cutedsl_schedule,
    "dsa_trtllm_cutedsl_fp4_mqa_logits": _case_dsa_trtllm_cutedsl_fp4_mqa_logits,
    "dsa_trtllm_cutedsl_fp8_mqa_logits": _case_dsa_trtllm_cutedsl_fp8_mqa_logits,
    "dsa_index_k_write_pack_query": _case_dsa_index_k_write_pack_query,
    "dsa_index_k_write_pack_query_mla": _case_dsa_index_k_write_pack_query_mla,
    "kvcache_index_k_block_split_scatter": _case_kvcache_index_k_block_split_scatter,
    "kvcache_index_k_layernorm_scatter": _case_kvcache_index_k_layernorm_scatter,
    "kvcache_index_k_layernorm_fp8_scatter": _case_kvcache_index_k_layernorm_fp8_scatter,
    "kvcache_quantize_index_k_rows": _case_kvcache_quantize_index_k_rows,
    "kvcache_index_k_layernorm_rope_fp8_scatter": _case_kvcache_index_k_layernorm_rope_fp8_scatter,
}


@pytest.mark.parametrize("case_name", list(_CASES))
def test_pdl_kernel_waits_for_upstream_write(case_name):
    real, run = _CASES[case_name]()

    # Reference first: it also compiles the kernel, so the raced launch below
    # reaches the GPU while the producer is still spinning.
    expected = run(real.clone())
    torch.cuda.synchronize()

    # Race path: no host sync between the producer and the kernel under test.
    race_buf = _poison_like(real)
    _publish_with_delay(real, race_buf, _DELAY_NS)
    actual = run(race_buf)
    torch.cuda.synchronize()

    _assert_tuples_close(actual, expected)


def _refresh_source(source: torch.Tensor) -> None:
    """Mutate ``source`` in place with valid values of its dtype for graph replay."""
    if source.dtype in (torch.float32, torch.bfloat16, torch.float16):
        source.normal_()
    elif source.dtype == torch.float8_e4m3fn:
        source.copy_(
            torch.randn(source.shape, dtype=torch.bfloat16, device=source.device).to(
                torch.float8_e4m3fn
            )
        )
    elif source.dtype == torch.uint8:
        source.random_(0, 255)
    else:
        # Integer index/length/record tensors have domain invariants (bounds,
        # valid bit patterns); flip row order so every replay writes new data
        # without violating those bounds.
        source.copy_(source.flip(0))


@pytest.mark.parametrize("case_name", list(_CASES))
def test_pdl_kernel_waits_for_upstream_write_under_cuda_graph(case_name):
    real, run = _CASES[case_name]()

    # CUDA graphs require a warm-up launch outside the capture on buffers
    # that are not reused by the capture itself.
    warmup_real = real.clone()
    warmup_buf = _poison_like(warmup_real)
    _publish_with_delay(warmup_real, warmup_buf, _DELAY_NS)
    run(warmup_buf)
    torch.cuda.synchronize()

    source = real.clone()
    race_buf = _poison_like(real)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        race_buf.view(torch.uint8).fill_(0xAB)
        _publish_with_delay(source, race_buf, _DELAY_NS)
        captured = run(race_buf)

    for _ in range(3):
        _refresh_source(source)
        graph.replay()
        torch.cuda.synchronize()
        actual = tuple(tensor.clone() for tensor in captured)

        expected = run(source.clone())
        torch.cuda.synchronize()

        _assert_tuples_close(actual, expected)


@pytest.fixture
def rmha_decode_v2():
    from tokenspeed_kernel import platform as ts_platform

    if not (
        ts_platform.current_platform().is_nvidia
        and ts_platform.ArchVersion(10, 0)
        <= ts_platform.current_platform().arch_version
        <= ts_platform.ArchVersion(10, 7)
    ):
        pytest.skip("rel_mha_decode_tsmha_v2 requires NVIDIA Blackwell (sm100-sm107)")

    pytest.importorskip(
        "tokenspeed_kernel.ops.attention.rmha._cute_dsl.fmha_bias_helper"
    )
    from tokenspeed_kernel.ops.attention.rmha._cute_dsl.rel_decode_v2 import (
        rel_mha_decode_tsmha_v2,
    )

    return rel_mha_decode_tsmha_v2


@pytest.mark.parametrize("window_left", [-1, 127])
@pytest.mark.parametrize("raced_input", ["gate", "sink"])
def test_rmha_decode_exit_early_pdl_waits_for_gate_and_sink(
    rmha_decode_v2, window_left, raced_input
):
    """All-exit-early RMHA decode CTAs must wait on PDL before releasing reduction.

    ``reduction_kernel`` loads ``gate`` and ``sink`` before its own
    ``gdc_wait()``, relying on the preceding decode grid to have waited first.
    When every CTA takes ``exit_early`` (``cache_seqlens == 0``), skipping
    ``gdc_wait()`` lets ``reduction_kernel`` read NaN-poisoned ``gate``/``sink``
    before the upstream producer publishes valid values.
    """
    torch.manual_seed(301)
    batch, heads_q, heads_kv, head_dim = 4, 12, 2, 128
    page_size, num_pages, extent = 128, 4, 128
    q = torch.randn(batch, heads_q, head_dim, dtype=torch.bfloat16, device=DEVICE)
    k_cache = torch.randn(
        num_pages, page_size, heads_kv, head_dim, dtype=torch.bfloat16, device=DEVICE
    )
    v_cache = torch.randn(
        num_pages, page_size, heads_kv, head_dim, dtype=torch.bfloat16, device=DEVICE
    )
    page_table = torch.zeros(batch, 1, dtype=torch.int32, device=DEVICE)
    cache_seqlens = torch.zeros(batch, dtype=torch.int32, device=DEVICE)
    rel_logits = torch.zeros(
        batch, heads_q, extent, dtype=torch.bfloat16, device=DEVICE
    )
    real_gate = torch.ones(
        batch, heads_q * head_dim, dtype=torch.bfloat16, device=DEVICE
    )
    real_sink = torch.zeros(batch, heads_q, dtype=torch.bfloat16, device=DEVICE)

    def run(gate_t, sink_t):
        return rmha_decode_v2(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            rel_logits=rel_logits,
            window_left=window_left,
            enable_pdl=True,
            prediction=1,
            output_dtype=torch.bfloat16,
            return_lse=False,
            gate=gate_t,
            sink=sink_t,
        )

    # Warm up and compute reference (compiles kernel and allocates split workspaces).
    expected = run(real_gate, real_sink)
    torch.cuda.synchronize()
    assert not torch.isnan(expected).any()

    # Poison with NaN rather than 0xAB (finite in BF16): empty contexts have
    # zero attention output and -inf LSE, so 0 * sigmoid(finite) masks a race
    # whereas 0 * sigmoid(NaN) or sigmoid(-inf - NaN) propagates NaN.
    def race_once():
        raced_gate = real_gate
        raced_sink = real_sink
        if raced_input == "gate":
            raced_gate = torch.full_like(real_gate, float("nan"))
            _publish_with_delay(real_gate, raced_gate, _DELAY_NS)
        else:
            raced_sink = torch.full_like(real_sink, float("nan"))
            _publish_with_delay(real_sink, raced_sink, _DELAY_NS)
        actual = run(raced_gate, raced_sink)
        torch.cuda.synchronize()
        _assert_tuples_close(actual, expected)

    for _ in range(5):
        race_once()

    # Verify the same race under CUDA graph replay.
    graph_src = real_gate.clone() if raced_input == "gate" else real_sink.clone()
    graph_buf = torch.full_like(graph_src, float("nan"))
    _publish_with_delay(graph_src, graph_buf, _DELAY_NS)
    run(
        graph_buf if raced_input == "gate" else real_gate,
        graph_buf if raced_input == "sink" else real_sink,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_buf.fill_(float("nan"))
        _publish_with_delay(graph_src, graph_buf, _DELAY_NS)
        captured = run(
            graph_buf if raced_input == "gate" else real_gate,
            graph_buf if raced_input == "sink" else real_sink,
        )

    for _ in range(5):
        graph.replay()
        torch.cuda.synchronize()
        _assert_tuples_close(captured, expected)


@pytest.mark.parametrize("next_length", [0, 128])
def test_rmha_decode_pdl_waits_before_reusing_split_workspace(
    rmha_decode_v2, next_length
):
    """An inactive split must not overwrite the previous reduction's max or sum."""
    torch.manual_seed(5088)
    heads_q, heads_kv, head_dim = 12, 2, 128
    page_size, num_pages = 128, 32

    def rand(*shape):
        return torch.empty(shape, device=DEVICE, dtype=torch.bfloat16).normal_(0, 0.45)

    q = rand(1, heads_q, head_dim)
    k_cache = rand(num_pages, page_size, heads_kv, head_dim)
    v_cache = rand(num_pages, page_size, heads_kv, head_dim)
    rel_logits = rand(1, heads_q, 128)
    gate = rand(1, heads_q * head_dim)
    sink = rand(1, heads_q)
    page_table = torch.arange(num_pages, device=DEVICE, dtype=torch.int32)[None, :]
    long = torch.tensor([num_pages * page_size], device=DEVICE, dtype=torch.int32)
    short = torch.tensor([next_length], device=DEVICE, dtype=torch.int32)

    def run(lengths, *, enable_pdl):
        return rmha_decode_v2(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=lengths,
            rel_logits=rel_logits,
            window_left=-1,
            enable_pdl=enable_pdl,
            prediction=1,
            output_dtype=torch.bfloat16,
            return_lse=False,
            gate=gate,
            sink=sink,
        )

    expected = run(long, enable_pdl=False), run(short, enable_pdl=False)
    run(long, enable_pdl=True)  # Compile and allocate before capture.
    torch.cuda.synchronize()

    # Same shape and workspace. The first decode uses all splits, the next
    # uses at most split 0. Nothing may serialize the two calls in the graph.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first = run(long, enable_pdl=True)
        second = run(short, enable_pdl=True)

    # Scheduling varies across replays. Corruption can be finite and only
    # affect the first output, so check both bit for bit on every replay.
    for _ in range(128):
        graph.replay()
        torch.cuda.synchronize()
        _assert_tuples_close((first, second), expected)
