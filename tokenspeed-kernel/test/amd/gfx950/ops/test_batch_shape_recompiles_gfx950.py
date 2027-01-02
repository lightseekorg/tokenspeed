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

"""GFX950 kernels launched with batch-shaped arguments must not recompile.

Same pattern as ``test/ops/test_batch_shape_recompiles.py``: warm each integer
specialization class, then sweep the batch-dependent value inside
``assert_no_triton_compile``.
"""

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

DEVICE = "cuda"


def test_mxfp4_activation_quantize_row_count():
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import quantize

    x = torch.randn(2000, 512, device=DEVICE, dtype=torch.bfloat16)
    full, _ = quantize._quantize_mxfp4_activation(x)

    def run(rows):
        # Rows quantize independently: a shorter batch is a prefix.
        out, _ = quantize._quantize_mxfp4_activation(x[:rows])
        torch.testing.assert_close(out, full[:rows], rtol=0, atol=0)

    # 128 rows and up take the tiled kernel, fewer the scalar one.
    for rows in (128, 129, 32, 33):
        run(rows)
    with assert_no_triton_compile(
        quantize._mxfp4_quantize_cdna4_scale_tiled_kernel,
        quantize._mxfp4_quantize_cdna4_scale_kernel,
    ):
        for rows in (130, 1483, 1800, 48, 97, 100):
            run(rows)


def test_mha_extend_split_count():
    from tokenspeed_kernel.ops.attention.mha import mha_extend_with_kvcache
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha import extend

    heads, kv_heads, dim, page, q_len = 8, 2, 128, 64, 4
    k_cache = torch.randn(65, page, kv_heads, dim, device=DEVICE, dtype=torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    # A fixed table width keeps the table stride out of the sweep.
    table = torch.arange(1, 65, dtype=torch.int32, device=DEVICE)[None]
    q = torch.randn(q_len, heads, dim, device=DEVICE, dtype=torch.bfloat16)
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=DEVICE)

    def run(kv_len):
        # One request over two KV heads under-fills the GPU, so the split count
        # follows the page count: half the pages, clamped to [8, 32].
        out = mha_extend_with_kvcache(
            q=q,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=torch.tensor([0, kv_len], dtype=torch.int32, device=DEVICE),
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=table,
            cache_seqlens=torch.tensor([kv_len], dtype=torch.int32, device=DEVICE),
            max_seqlen_q=q_len,
            max_seqlen_k=kv_len,
            solution="gluon",
        )
        k = k_cache[1:].flatten(0, 1)[:kv_len].float().repeat_interleave(4, dim=1)
        v = v_cache[1:].flatten(0, 1)[:kv_len].float().repeat_interleave(4, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q.float(), k) * dim**-0.5
        expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)
        torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)

    # 32 pages give 16 splits and 18 pages give 9: both integer classes.
    run(32 * page)
    run(18 * page)
    with assert_no_triton_compile(
        extend.gluon_mha_extend_split_gfx950, extend.gluon_mha_extend_reduce_gfx950
    ):
        # 10, 11, 13, 20 and 32 splits.
        for pages in (20, 22, 26, 40, 64):
            run(pages * page - 5)


# Request lengths per batch: the batch size runs across the persistent
# scheduler's slot split (512 workgroups / 32 heads = 16 batch slots), including
# a partly filled last batch group (17 requests), and the longest query length
# is 1, divisible by 16, or neither.
_PREFILL_BATCHES = (
    [1],
    [64, 200],
    [130, 1, 77],
    [16] * 7,
    [129, 64, 1, 300, 16, 5, 90, 33, 250, 48, 2, 7, 140, 64, 31, 99],
    [40] * 17,
    [96, 3] * 16,
)


def _prefill_inputs(heads, kv_heads, dim, lengths):
    generator = torch.Generator(device=DEVICE).manual_seed(len(lengths))
    tokens = sum(lengths)

    def rand(*shape):
        return torch.randn(
            *shape, device=DEVICE, dtype=torch.bfloat16, generator=generator
        )

    q = rand(tokens, heads, dim)
    k = rand(tokens, kv_heads, dim)
    v = rand(tokens, kv_heads, dim)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    cu_gpu = torch.tensor(cu, dtype=torch.int32, device=DEVICE)
    return q, k, v, cu, cu_gpu


def _check_batch_matches_single_requests(run, lengths, out, lse):
    # Every (request, head, query block) tile is computed alone, so a request's
    # result must not depend on the batch around it or the slot split.
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    for index, length in enumerate(lengths):
        rows = slice(cu[index], cu[index + 1])
        single_out, single_lse = run(lengths, single=index)
        torch.testing.assert_close(out[rows], single_out, rtol=0, atol=0)
        torch.testing.assert_close(lse[rows], single_lse, rtol=0, atol=0)


@pytest.mark.parametrize(
    "window_left,skip_softmax_threshold", [(-1, 0.0), (-1, 1e-3), (100, 0.0)]
)
def test_mha_prefill_batch_size(window_left, skip_softmax_threshold):
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha import prefill

    heads, kv_heads, dim = 32, 8, 128

    def run(lengths, single=None):
        q, k, v, cu, cu_gpu = _prefill_inputs(heads, kv_heads, dim, lengths)
        if single is not None:
            rows = slice(cu[single], cu[single + 1])
            q, k, v = q[rows], k[rows], v[rows]
            lengths = [lengths[single]]
            cu = [0, lengths[0]]
            cu_gpu = torch.tensor(cu, dtype=torch.int32, device=DEVICE)
        return prefill.launch_gluon_mha_prefill_gfx950(
            q,
            k,
            v,
            cu_gpu,
            cu,
            max(lengths),
            window_left=window_left,
            return_lse=True,
            skip_softmax_threshold=skip_softmax_threshold,
        )

    # The batch size and longest query length are unspecialized: one compile.
    run([5])
    with assert_no_triton_compile(
        prefill.gluon_mha_prefill_gfx950, prefill.gluon_mha_prefill_sliding_gfx950
    ):
        for lengths in _PREFILL_BATCHES:
            out, lse = run(lengths)
            _check_batch_matches_single_requests(run, lengths, out, lse)


@pytest.mark.parametrize("window_left", [-1, 100])
def test_rel_mha_prefill_batch_size(window_left):
    from tokenspeed_kernel_amd.ops.gfx950.attention.rmha import prefill

    heads, kv_heads, dim, rel_extent = 32, 8, 128, 512

    def run(lengths, single=None):
        q, k, v, cu, cu_gpu = _prefill_inputs(heads, kv_heads, dim, lengths)
        # Seeded apart from Q, K and V, so the bias is not a copy of Q.
        generator = torch.Generator(device=DEVICE).manual_seed(1000 + len(lengths))
        rel_logits = torch.randn(
            cu[-1],
            heads,
            rel_extent,
            device=DEVICE,
            dtype=torch.bfloat16,
            generator=generator,
        )
        if single is not None:
            rows = slice(cu[single], cu[single + 1])
            q, k, v, rel_logits = q[rows], k[rows], v[rows], rel_logits[rows]
            lengths = [lengths[single]]
            cu = [0, lengths[0]]
            cu_gpu = torch.tensor(cu, dtype=torch.int32, device=DEVICE)
        return prefill.launch_gluon_rel_mha_prefill_gfx950(
            q,
            k,
            v,
            rel_logits,
            cu_gpu,
            cu,
            max(lengths),
            window_left=window_left,
            return_lse=True,
        )

    # The batch size and longest query length are unspecialized: one compile.
    run([5])
    with assert_no_triton_compile(
        prefill.gluon_rel_mha_prefill_gfx950,
        prefill.gluon_rel_mha_prefill_sliding_gfx950,
    ):
        for lengths in _PREFILL_BATCHES:
            out, lse = run(lengths)
            _check_batch_matches_single_requests(run, lengths, out, lse)


@pytest.mark.parametrize("window", [-1, 127])
def test_mha_prefill_token_stride_and_request_count(window):
    from tokenspeed_kernel.numerics.torch.attention.mha import torch_dense_attention
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha import prefill

    heads, kv_heads, dim = 16, 2, 64
    q_width, kv_width = heads * dim, kv_heads * dim
    # One projection row holds Q, K, V and the output gate, so views into it
    # step over the whole row while copies step over their own heads only.
    packed = torch.randn(
        1600, 2 * q_width + 2 * kv_width, device=DEVICE, dtype=torch.bfloat16
    )
    q_rows, k_rows, v_rows, _ = packed.split(
        (q_width, kv_width, kv_width, q_width), dim=-1
    )

    def run(seqlens, views):
        tokens = sum(seqlens)
        q = q_rows[:tokens].view(tokens, heads, dim)
        k = k_rows[:tokens].view(tokens, kv_heads, dim)
        v = v_rows[:tokens].view(tokens, kv_heads, dim)
        if not views:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        cu = [0]
        for length in seqlens:
            cu.append(cu[-1] + length)
        out = prefill.launch_gluon_mha_prefill_gfx950(
            q,
            k,
            v,
            torch.tensor(cu, dtype=torch.int32, device=DEVICE),
            cu,
            max(seqlens),
            window_left=window,
        )
        for start, end in zip(cu, cu[1:]):
            expected, _ = torch_dense_attention(
                q[start:end],
                k[start:end],
                v[start:end],
                scale=dim**-0.5,
                causal_offset=0,
                window_left=window if window >= 0 else None,
                sinks=None,
            )
            torch.testing.assert_close(
                out[start:end].float(), expected, rtol=2e-2, atol=2e-2
            )

    run([300], views=False)
    with assert_no_triton_compile(
        prefill.gluon_mha_prefill_gfx950, prefill.gluon_mha_prefill_sliding_gfx950
    ):
        # The packed views of a short prompt next to the copies of a long one
        # are what a server sees from one model; then request counts of 6,
        # 16 and 40 (past the 32 requests a full grid holds per round) and
        # longest requests on and off multiples of 16.
        run([300], views=True)
        run([17, 250, 64, 5, 100, 33], views=True)
        run([32] * 16, views=False)
        run([40, 1] * 20, views=True)
        run([1], views=False)


def _extend_warmup_cases():
    """Full attention, which adds the split and reduce variants, in every
    dtype and head dim; each sliding window in both dtypes and both head
    dims, one dtype per head dim.

    FP8 caches run the products on the F8F6F4 MFMA, a separate set of
    variants. Head dim 256 (24 query heads over 4 KV heads) runs
    single-buffered."""
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    heads = {"hd64": (16, 2, 64), "hd256": (24, 4, 256)}
    cases = [
        ("hd64", -1, bf16),
        ("hd64", -1, fp8),
        ("hd256", -1, bf16),
        ("hd256", -1, fp8),
        ("hd64", 127, fp8),
        ("hd256", 127, bf16),
        ("hd64", 2047, bf16),
        ("hd256", 2047, fp8),
    ]
    return [
        pytest.param(
            window,
            dtype,
            *heads[head],
            id=f"{head}-{window}-dtype{0 if dtype == bf16 else 1}",
        )
        for head, window, dtype in cases
    ]


@pytest.mark.parametrize("window,dtype,heads,kv_heads,dim", _extend_warmup_cases())
def test_mha_extend_startup_warmup_covers_every_variant(
    window, dtype, heads, kv_heads, dim
):
    from tokenspeed_kernel.numerics.torch.attention.mha import (
        gather_pages,
        torch_dense_attention,
    )
    from tokenspeed_kernel.ops.attention.mha import mha_extend_with_kvcache
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha import extend

    page, width, slots = 64, 160, 80
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    cache_shape = (1 + slots * width, page, kv_heads, dim)
    k_cache = torch.randn(cache_shape, device=DEVICE, generator=generator).to(dtype)
    v_cache = torch.randn(cache_shape, device=DEVICE, generator=generator).to(dtype)
    tables = 1 + torch.arange(slots * width, dtype=torch.int32, device=DEVICE)
    tables = tables.view(slots, width)
    queries_pool = torch.randn(8192, heads, dim, device=DEVICE, generator=generator)
    queries_pool = queries_pool.to(dtype)
    # FP8 rounds the probabilities to 3 mantissa bits: on these inputs the
    # worst output needs 0.02 where BF16 needs 0.002 (measured on MI350X).
    # BF16 keeps the file's 2e-2; FP8 gets 3e-2 for headroom.
    tol = 2e-2 if dtype == torch.bfloat16 else 3e-2

    def run(queries, prefix):
        lengths = [query + prefix for query in queries]
        cu_q, cu_kv = [0], [0]
        for query, length in zip(queries, lengths):
            cu_q.append(cu_q[-1] + query)
            cu_kv.append(cu_kv[-1] + length)
        q = queries_pool[: cu_q[-1]]
        out = mha_extend_with_kvcache(
            q=q,
            cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32, device=DEVICE),
            cu_seqlens_kv=torch.tensor(cu_kv, dtype=torch.int32, device=DEVICE),
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=tables[: len(queries)],
            cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device=DEVICE),
            max_seqlen_q=max(queries),
            max_seqlen_k=max(lengths),
            is_causal=True,
            window_left=window,
            solution="gluon",
        )
        for request, length in enumerate(lengths):
            start, end = cu_q[request], cu_q[request + 1]
            expected, _ = torch_dense_attention(
                q[start:end],
                gather_pages(k_cache, tables[request], length),
                gather_pages(v_cache, tables[request], length),
                scale=dim**-0.5,
                causal_offset=prefix,
                window_left=window if window >= 0 else None,
                sinks=None,
            )
            torch.testing.assert_close(
                out[start:end].float(), expected, rtol=tol, atol=tol
            )

    # Startup runs one extend shape; the launcher compiles the rest then.
    with kernel_warmup(enabled=True):
        run([100], 300)
    with assert_no_triton_compile(
        extend.gluon_mha_extend_gfx950,
        extend.gluon_mha_extend_split_gfx950,
        extend.gluon_mha_extend_reduce_gfx950,
    ):
        # Up to 64 queries take the 64-row tile (8 positions of the 8-head
        # group), longer ones the 128-row tile (16 positions). Equal lengths
        # take the per-request grid, mixed ones the ragged grid.
        # Small grids split full attention 6 to 8 ways, or 16 ways over 2048
        # cached tokens.
        for queries in ([40], [100], [60, 30, 20], [100, 70, 200]):
            run(queries, 300)
        for queries in ([40], [100], [60, 30, 20], [100, 70]):
            run(queries, 2048 - max(queries))
        # From 512 work-groups (256 query blocks of 2 KV heads) nothing
        # splits; 570 to 768 work-groups run single-buffered, 886 and 896
        # pipeline.
        for queries in (
            [60] * 40,
            [60] * 56,
            [120] * 40,
            [120] * 56,
            [64] + [20] * 79,
            [64] + [36] * 79,
            [120] + [60] * 79,
        ):
            run(queries, 300)
        # The 8-wave tile (32 positions): under full attention from 8192
        # cached keys, split for small grids and unsplit from 256 query
        # blocks; under a 2047-key window from a window of cached keys and a
        # work-group for every CU.
        if window < 0:
            for queries in (
                [100],
                [1024],
                [600, 70, 400],
                [512] * 8,
                [512] * 7 + [300],
            ):
                run(queries, 9000)
        if window == 2047:
            for queries in ([1024] * 4, [4096, 100]):
                run(queries, 2100)


def test_attn_res_startup_covers_prefill_and_decode_warp_counts():
    from tokenspeed_kernel.ops.residual import attn_res_fwd
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.attn_res import (
        gluon_attn_res_fwd_gfx950,
    )

    torch.manual_seed(31)
    hidden, tokens, blocks = 7168, 256, 5
    residual = torch.randn(tokens, hidden, device=DEVICE, dtype=torch.bfloat16)
    history = torch.randn(blocks, tokens, hidden, device=DEVICE, dtype=torch.bfloat16)
    score_weight = torch.randn(hidden, device=DEVICE, dtype=torch.bfloat16) * 0.01
    norm_weight = torch.ones(hidden, device=DEVICE, dtype=torch.bfloat16)

    def run(rows):
        return attn_res_fwd(
            residual[:rows],
            history[:, :rows],
            score_weight,
            norm_weight,
            out_norm_weight=norm_weight,
            num_valid_blocks=blocks,
        )

    # Prefill warms four warps. A small eager tail takes eight; graph capture
    # can fuse that layer and never reach this ordinary tail kernel.
    gluon_attn_res_fwd_gfx950.device_caches.clear()
    with kernel_warmup(enabled=True):
        expected = run(tokens)
    with assert_no_triton_compile(gluon_attn_res_fwd_gfx950):
        for rows in (1, 17):
            torch.testing.assert_close(run(rows), expected[:rows], atol=2e-2, rtol=1e-2)


def test_attn_res_append_warms_reads_of_the_new_snapshot():
    from tokenspeed_kernel.ops.residual import attn_res_fwd
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.attn_res import (
        gluon_attn_res_fwd_gfx950,
    )

    torch.manual_seed(32)
    hidden, tokens, blocks = 7168, 640, 5
    prefix = torch.randn(tokens, hidden, device=DEVICE, dtype=torch.bfloat16)
    history = torch.randn(blocks, tokens, hidden, device=DEVICE, dtype=torch.bfloat16)
    initial = history.clone()
    weight = torch.randn(hidden, device=DEVICE, dtype=torch.bfloat16) * 0.01
    norm = torch.ones_like(weight)
    delta = torch.randn_like(prefix)
    gluon_attn_res_fwd_gfx950.device_caches.clear()
    with kernel_warmup(enabled=True):
        attn_res_fwd(
            prefix,
            history,
            weight,
            norm,
            out_norm_weight=norm,
            num_valid_blocks=blocks - 1,
            block_write_idx=blocks - 1,
        )
    torch.testing.assert_close(history[:-1], initial[:-1], rtol=0, atol=0)
    torch.testing.assert_close(history[-1], prefix, rtol=0, atol=0)
    with assert_no_triton_compile(gluon_attn_res_fwd_gfx950):
        for rows in (583, 200, 8):
            for update in (None, delta[:rows]):
                live = prefix[:rows].clone()
                attn_res_fwd(
                    live,
                    history[:, :rows],
                    weight,
                    norm,
                    out_norm_weight=norm,
                    delta=update,
                    num_valid_blocks=blocks,
                )
                expected = prefix[:rows] if update is None else prefix[:rows] + update
                torch.testing.assert_close(live, expected, rtol=0, atol=0)


# FP8 caches run their own variants.
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("width", [1, 8], ids=["decode", "verify"])
def test_mha_decode_balanced_batch_size(dtype, width):
    """The balanced decode's schedule, split and reduce kernels take the batch
    as runtime values: no batch size compiles a new variant."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha import decode

    heads, kv_heads, dim, page = 16, 2, 64, 64
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    k_cache = torch.randn(
        200, page, kv_heads, dim, device=DEVICE, generator=generator
    ).to(dtype)
    v_cache = torch.randn(
        200, page, kv_heads, dim, device=DEVICE, generator=generator
    ).to(dtype)
    # A fixed table width keeps the table stride out of the sweep.
    table_width = 64

    def run(batch):
        q = torch.randn(batch * width, heads, dim, device=DEVICE).to(dtype)
        cache_seqlens = torch.randint(
            width,
            table_width * page,
            (batch,),
            dtype=torch.int32,
            device=DEVICE,
            generator=generator,
        )
        schedule = decode.launch_gluon_mha_decode_schedule_gfx950(
            q, k_cache, cache_seqlens, max_seqlen_q=width, window_left=-1, out=None
        )
        decode.launch_gluon_mha_decode_balanced_gfx950(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=torch.randint(
                1,
                200,
                (batch, table_width),
                dtype=torch.int32,
                device=DEVICE,
                generator=generator,
            ),
            cache_seqlens=cache_seqlens,
            max_seqlen_k=1 << 20,
            max_seqlen_q=width,
            schedule=schedule,
        )

    run(1)
    run(16)
    with assert_no_triton_compile(
        decode.gluon_mha_decode_schedule_gfx950,
        decode.gluon_mha_decode_balanced_gfx950,
        decode.gluon_mha_decode_balanced_reduce_gfx950,
    ):
        for batch in (3, 5, 7, 12, 24, 40, 70):
            run(batch)


def test_mxfp8_gemm_row_count():
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import mm

    n, k = 512, 1024
    a = (torch.randn(2560, k, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    a_scales = torch.randint(124, 130, (2560, k // 32), dtype=torch.uint8)
    b_scales = torch.randint(124, 130, (n, k // 32), dtype=torch.uint8)
    a_scales, b_scales = a_scales.to(DEVICE), b_scales.to(DEVICE)

    def run(rows):
        return mm.launch_gluon_mm_mxfp8_gfx950(
            a[:rows],
            b,
            a_scales[:rows],
            b_scales,
            torch.bfloat16,
            alpha=None,
            block_size=[1, 32],
            out=None,
        )

    full = run(2560)
    # The tile count follows the row count: 16 tiles and 6 warm both classes.
    run(2048)
    run(768)
    with assert_no_triton_compile(mm.gluon_mm_mxfp8_gfx950):
        # Ragged counts shift their last tile instead of specializing on M.
        for rows in (256, 300, 1280, 1531, 1792, 2559):
            # Rows are independent: a shorter batch is a prefix.
            torch.testing.assert_close(run(rows), full[:rows], rtol=0, atol=0)


def test_mxfp4_precomputed_route_row_count():
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import routing

    experts, topk = 256, 8

    def run(tokens):
        ids = torch.stack(
            [
                (torch.arange(topk, dtype=torch.int32, device=DEVICE) * 3 + row * 7)
                % experts
                for row in range(tokens)
            ]
        )
        weights = torch.randn(tokens, topk, device=DEVICE)
        metadata, gather, scatter, gate = routing.gluon_precomputed_topk_fused_route(
            weights, ids, experts
        )
        sizes = torch.bincount(ids.flatten(), minlength=experts).to(torch.int32)
        assert torch.equal(metadata.slice_sizes, sizes)
        assert torch.equal(metadata.slice_offs[1:], sizes.cumsum(0).to(torch.int32))
        assert torch.equal(gate, weights.flatten()[scatter.long()])
        assert torch.equal(gather, scatter // topk)

    # Row and block counts are unspecialized runtime arguments.
    run(5)
    with assert_no_triton_compile(routing._precomputed_topk_route):
        for tokens in (7, 8):
            run(tokens)


def test_mxfp4_moe_sorting_route_count():
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import moe_sorting

    experts, topk, block = 64, 8, 32
    generator = torch.Generator(device=DEVICE).manual_seed(3)

    def run(tokens, block=block):
        ids = torch.randint(
            0, experts, (tokens, topk), device=DEVICE, generator=generator
        ).int()
        weights = torch.rand(tokens, topk, device=DEVICE, generator=generator)
        sorted_ids, sorted_weights, block_experts, valid, _ = (
            moe_sorting.gluon_moe_sorting(
                ids,
                weights,
                experts,
                128,
                torch.bfloat16,
                block,
                use_minimum_route_chunks=False,
                runtime_rows=False,
                deterministic_order=False,
                single_chunk=False,
            )
        )
        assert int(valid[1]) == tokens
        slots = sorted_ids[: int(valid[0])]
        routed = slots != ((topk << 24) | tokens)
        position = torch.nonzero(routed).flatten()
        token, slot = slots[routed] & 0xFFFFFF, slots[routed] >> 24
        flat = token * topk + slot
        assert torch.equal(
            flat.sort().values, torch.arange(tokens * topk, device=DEVICE)
        )
        torch.testing.assert_close(sorted_weights[position], weights.flatten()[flat])
        assert torch.equal(block_experts[position // block], ids.flatten()[flat])

    # Prefill sizes vary routes per program and the padding block; neither recompiles.
    sweep = (100, 300, 1033, 1100, 3000, 8000)
    run(1030)
    with assert_no_triton_compile(
        moe_sorting._moe_sorting_stage1_kernel,
        moe_sorting._moe_sorting_stage2_kernel,
        moe_sorting._moe_sorting_stage3_kernel,
        moe_sorting._moe_sorting_stage4_kernel,
    ):
        for tokens in sweep:
            for padding_block in (16, 32, 64, 128):
                run(tokens, padding_block)


def test_moe_topk_row_count():
    from tokenspeed_kernel_amd.ops.gfx950.moe import _common

    experts, topk = 128, 4
    # Each row is a permutation of 0..127, exact in BF16, so the top-k has no ties.
    logits = torch.rand(2400, experts, device=DEVICE).argsort(-1).bfloat16()

    def run(rows):
        indices = _common.topk(logits[:rows], topk).indx
        expected = torch.topk(logits[:rows].float(), topk).indices
        assert torch.equal(indices.long().sort(-1).values, expected.sort(-1).values)

    # The routing bitmatrix pads its rows to 32, so its stride follows the batch.
    run(64)
    run(65)
    with assert_no_triton_compile(_common._topk_forward):
        for rows in (97, 130, 1483, 2336):
            run(rows)


def test_iris_allreduce_sizes():
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")
    from tokenspeed_kernel._triton import gl
    from tokenspeed_kernel.ops.communication._iris import all_reduce as comm

    buf = torch.empty(1 << 22, device=DEVICE, dtype=torch.bfloat16)
    flags = torch.zeros(1024, device=DEVICE, dtype=torch.int32)
    heaps = [1 << 40] * 8
    policy = comm.iris_arch_policy()
    common = dict(RANK=0, WORLD_SIZE=8)
    common.update(WORDS_PER_LANE=2, ELEMENT_DTYPE=gl.bfloat16, ELEMENTS_PER_WORD=4)
    common.update(
        PEER_PAYLOAD_LOAD_CACHE=policy.peer_payload_load,
        PEER_SIGNAL_STORE_CACHE=policy.peer_signal_store,
    )

    # Compile only: the allreduce itself needs the symmetric heap of every rank.
    def two_stage(words):
        tiles = -(-words // 128)
        comm.iris_pull_twoshot.warmup(
            buf,
            buf,
            buf,
            flags,
            *heaps,
            PARTITION_WORDS=words,
            BLOCK_WORDS=128,
            NUM_PROGRAMS=min(tiles, 84),
            NUM_TILES=tiles,
            NUM_WARPS=8,
            EXIT_BARRIER=True,
            RANK_ORDERED=False,
            num_warps=8,
            grid=(1,),
            **common,
        )

    def one_stage(numel):
        tiles = -(-numel // 512)
        comm.iris_pull_oneshot.warmup(
            buf,
            buf,
            flags,
            *heaps,
            TOTAL_NUMEL=numel,
            BLOCK_SIZE=512,
            NUM_PROGRAMS=min(tiles, 84),
            NUM_TILES=tiles,
            NUM_WARPS=1,
            PUBLISH_READY=False,
            num_warps=1,
            grid=(1,),
            **common,
        )

    # The reduced size follows the batch, and so do the tile and program counts.
    two_stage(60480)
    two_stage(60481)
    one_stage(7168 * 3)
    one_stage(7168 * 3 + 1)
    with assert_no_triton_compile(
        comm.iris_pull_twoshot,
        comm.iris_pull_oneshot,
    ):
        for words in (157248, 996240, 236880, 79296):
            two_stage(words)
        for numel in (7168 * 5, 7168 * 11, 7168 * 29 + 3):
            one_stage(numel)


@pytest.mark.parametrize("moe", [False, True], ids=["plain", "moe_topk"])
def test_iris_lamport_allreduce_row_count(moe):
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_lamport_allreduce,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.moe_reduce import (
        iris_k3moe_lamport_allreduce_topk,
    )

    data = torch.empty(512, device=DEVICE, dtype=torch.bfloat16)
    epochs = torch.empty(8, device=DEVICE, dtype=torch.int32)
    peers = tuple((1 << 40) + rank * (1 << 24) for rank in range(8))
    common = dict(RANK=0, WORLD_SIZE=8, MAX_ELEMENTS=7168 * 256, NUM_STAGES=3)
    common.update(PEER_SIGNAL_STORE_CACHE=".wt", num_warps=1, grid=(1,))
    kernel = iris_k3moe_lamport_allreduce_topk if moe else iris_lamport_allreduce

    # Compile only, as above. The payload follows the batch.
    def compile_for(rows):
        if moe:
            kernel.warmup(
                data,
                data,
                data,
                data,
                epochs,
                peers,
                TOTAL_ELEMENTS=rows * 10752,
                ROUTED_ELEMENTS=rows * 3584,
                ROUTED_WIDTH=3584,
                TOPK=8,
                **common,
            )
        else:
            kernel.warmup(
                data, data, data, epochs, *peers, TOTAL_ELEMENTS=rows * 7168, **common
            )

    assert_warmup_covers((kernel,), lambda: compile_for(1), compile_for, (5, 16, 63))


# The plain reduction, the one that folds GLM-5's TP8 MoE finalize (top-8
# routes and a shared expert) into its read of the partial, and the one that
# also writes the norm as FP8 codes and per-128 group scales.
@pytest.mark.parametrize(
    "moe_combine,fp8_out",
    [(None, False), ((8, True), False), (None, True)],
    ids=["plain", "moe_combine", "fp8_out"],
)
def test_iris_lamport_residual_rmsnorm_row_count(moe_combine, fp8_out):
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
    )
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
        iris_lamport_residual_rmsnorm,
    )

    width = 6144
    data = torch.empty(width, device=DEVICE, dtype=torch.bfloat16)
    heaps = tuple((1 << 40) + rank * (1 << 24) for rank in range(4))
    policy = iris_arch_policy()

    # Compile only, as above. The fused all-reduce + RMSNorm takes each
    # window's row count, which follows the batch.
    top_k, has_shared = moe_combine or (1, False)
    # Without FP8 outputs the launch passes the norm output in their place.
    codes = torch.empty(width, device=DEVICE, dtype=torch.float8_e4m3fn)
    scales = torch.empty(width // 128, device=DEVICE, dtype=torch.float32)
    fp8_outputs = (codes, scales) if fp8_out else (data, data)

    def compile_for(rows):
        iris_lamport_residual_rmsnorm.warmup(
            *(data,) * 7,
            heaps,
            rows,
            data,
            data,
            *fp8_outputs,
            RANK=0,
            WIDTH=width,
            MAX_LOCAL_ROWS=LamportResidualRMSNorm.MAX_ROWS // len(heaps),
            EPS=1e-5,
            CHUNKS=LamportResidualRMSNorm.CHUNKS,
            ELEMENTS_PER_THREAD=8,
            NUM_WARPS=LamportResidualRMSNorm.NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE=policy.peer_signal_store,
            WAIT_STORES=policy.wait_stores,
            MOE_COMBINE=moe_combine is not None,
            TOP_K=top_k,
            HAS_SHARED=has_shared,
            FP8_OUT=fp8_out,
            num_warps=LamportResidualRMSNorm.NUM_WARPS,
            grid=(1,),
        )

    assert_warmup_covers(
        (iris_lamport_residual_rmsnorm,),
        lambda: compile_for(1),
        compile_for,
        (4, 5, 16, 63, 128),
    )


def test_dsa_decode_scorer_table_width():
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _dsa_decode_logits_fp8_kernel,
    )

    q = torch.empty(1, 32, 128, device=DEVICE, dtype=torch.bfloat16)
    cache = torch.empty(256, device=DEVICE, dtype=torch.uint8)
    weights = torch.empty(1, 32, device=DEVICE, dtype=torch.float32)
    lengths = torch.empty(1, device=DEVICE, dtype=torch.int32)
    table = torch.empty(16, device=DEVICE, dtype=torch.int32)
    logits = torch.empty(512, device=DEVICE, dtype=torch.float32)

    # Compile only. A KVP rank's block table and logits widths follow the
    # batch's longest request.
    def compile_for(columns):
        _dsa_decode_logits_fp8_kernel.warmup(
            q,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.int32),
            weights,
            lengths,
            table,
            logits,
            columns,
            columns * 64,
            lengths,
            EXPLICIT_ROWS=True,
            INITIAL_TOKENS=0,
            LOCAL_TOKENS=0,
            page_size=64,
            row_bytes=132,
            page_stride_bytes=8448,
            max_seq_len=columns * 64,
            block_base=0,
            num_heads=32,
            head_dim=128,
            UE8M0=False,
            num_groups=1,
            softmax_scale=1.0,
            q_len_per_req=1,
            BLOCK_N=64,
            BLOCK_D=64,
            ENABLE_PDL=False,
            num_warps=4,
            num_stages=1,
            grid=(1,),
        )

    assert_warmup_covers(
        (_dsa_decode_logits_fp8_kernel,),
        lambda: compile_for(16),
        compile_for,
        (1, 16386),
    )
