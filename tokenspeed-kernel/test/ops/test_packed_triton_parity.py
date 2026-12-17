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

"""Uniform-layout parity and contract tests for isolated packed Triton kernels."""

from __future__ import annotations

import contextlib
import inspect

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo


@contextlib.contextmanager
def _ensure_platform_for_cpu_contracts():
    cpu_override = not torch.cuda.is_available() and not (
        hasattr(torch, "npu") and torch.npu.is_available()
    )
    if cpu_override:
        Platform.override(
            PlatformInfo(
                vendor="nvidia",
                arch_version=ArchVersion(8, 0),
                device_name="cpu-contract-test",
                device_count=1,
                total_memory=80 * 1024**3,
                memory_bandwidth=2000.0,
                sm_count=108,
                max_threads_per_sm=2048,
                max_shared_memory_per_sm=164 * 1024,
            )
        )
    try:
        yield
    finally:
        if cpu_override:
            Platform.reset()


def _uniform_csr(
    bs: int, width: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    query_start_loc = torch.arange(bs + 1, dtype=torch.int32, device=device) * width
    row_owners = (
        torch.arange(bs, dtype=torch.int32, device=device)
        .repeat_interleave(width)
        .contiguous()
    )
    return query_start_loc, row_owners


# ---------------------------------------------------------------------------
# CPU contract and constant parity assertions.
# ---------------------------------------------------------------------------


def test_packed_rejection_shares_native_constants_and_signature() -> None:
    with _ensure_platform_for_cpu_contracts():
        from tokenspeed_kernel.ops.sampling.triton import packed_rejection, rejection

        assert packed_rejection.COIN_OFFSET_SALT == rejection.COIN_OFFSET_SALT
        assert packed_rejection.COIN_OFFSET_SALT == (1 << 41)
        assert packed_rejection._REJECTION_BLOCK_SIZE == rejection._REJECTION_BLOCK_SIZE
        assert packed_rejection._NUM_FLOAT_STATS == rejection._NUM_FLOAT_STATS

        for rows, vocab in ((0, 1024), (4, 1024), (7, 2051), (16, 129280)):
            assert packed_rejection.verify_rows_no_filter_scratch_shape(
                rows, vocab
            ) == rejection.verify_rows_no_filter_scratch_shape(rows, vocab)

        native_params = list(
            inspect.signature(
                rejection.verify_rows_no_filter_from_pools
            ).parameters.items()
        )
        packed_params = list(
            inspect.signature(
                packed_rejection.verify_rows_no_filter_from_pools
            ).parameters.items()
        )
        assert packed_params[: len(native_params)] == native_params
        extra = dict(packed_params[len(native_params) :])
        assert set(extra) == {"row_owners", "query_start_loc"}
        for param in extra.values():
            assert param.kind is inspect.Parameter.KEYWORD_ONLY
            assert param.default is None


def test_packed_topk_topp_shares_native_constants_and_signature() -> None:
    with _ensure_platform_for_cpu_contracts():
        from tokenspeed_kernel.ops.sampling.triton import (
            packed_topk_topp,
            rejection,
            topk_topp,
        )

        assert packed_topk_topp.COIN_OFFSET_SALT == topk_topp.COIN_OFFSET_SALT
        assert packed_topk_topp.COIN_OFFSET_SALT == rejection.COIN_OFFSET_SALT

        native_params = list(
            inspect.signature(
                topk_topp.verify_rows_top_k_top_p_from_pools
            ).parameters.items()
        )
        packed_params = list(
            inspect.signature(
                packed_topk_topp.verify_rows_top_k_top_p_from_pools
            ).parameters.items()
        )
        assert packed_params[: len(native_params)] == native_params
        extra = dict(packed_params[len(native_params) :])
        assert set(extra) == {"row_owners", "query_start_loc"}
        for param in extra.values():
            assert param.kind is inspect.Parameter.KEYWORD_ONLY
            assert param.default is None


def test_packed_common_uniform_csr_and_input_validation() -> None:
    with _ensure_platform_for_cpu_contracts():
        from tokenspeed_kernel.ops.sampling.triton import packed_common

        bs, width, k = 3, 4, 2
        rows = bs * width
        indptr, owners = _uniform_csr(bs, width, "cpu")
        row_idx = torch.arange(rows, dtype=torch.int32)
        assert torch.equal(owners, row_idx // width)
        assert torch.equal(row_idx - indptr[owners], row_idx % width)
        assert torch.equal(
            indptr[owners + 1] - indptr[owners], torch.full((rows,), width)
        )

        req_pool_indices = torch.arange(bs, dtype=torch.int32)
        candidates = torch.zeros((bs, width), dtype=torch.int32)
        q = torch.full((bs, width - 1, k), 0.5, dtype=torch.float32)
        q_ids = torch.zeros((bs, width - 1, k), dtype=torch.int32)
        slot = torch.full((bs, width), -1, dtype=torch.int32)
        pos = torch.zeros((bs, width), dtype=torch.int32)
        row_accept = torch.zeros((rows,), dtype=torch.int32)
        row_token = torch.zeros((rows,), dtype=torch.int32)

        with pytest.raises(ValueError, match="both CSR boundaries and row owners"):
            packed_common.check_draft_q_inputs(
                fn_name="packed_parity",
                rows=rows,
                num_tokens_per_req=width,
                req_pool_indices=req_pool_indices,
                candidates=candidates,
                q=q,
                q_ids=q_ids,
                slot=slot,
                pos=pos,
                row_accept=row_accept,
                row_token=row_token,
                query_start_loc=indptr,
                row_owners=None,
            )

        with pytest.raises(ValueError, match="invalid CSR verify row mapping"):
            packed_common.check_draft_q_inputs(
                fn_name="packed_parity",
                rows=rows,
                num_tokens_per_req=width,
                req_pool_indices=req_pool_indices,
                candidates=candidates,
                q=q,
                q_ids=q_ids,
                slot=slot,
                pos=pos,
                row_accept=row_accept,
                row_token=row_token,
                query_start_loc=indptr,
                row_owners=owners,
            )


def test_packed_gdn_shares_native_launch_contract() -> None:
    with _ensure_platform_for_cpu_contracts():
        from tokenspeed_kernel.ops.attention.gdn import (
            packed_triton as gdn_packed_triton,
        )
        from tokenspeed_kernel.ops.attention.gdn import triton as gdn_triton

        native_params = list(
            inspect.signature(
                gdn_triton._launch_fused_gdn_decode_update
            ).parameters.items()
        )
        packed_params = list(
            inspect.signature(
                gdn_packed_triton._launch_fused_gdn_decode_update
            ).parameters.items()
        )
        assert packed_params[: len(native_params)] == native_params
        extra = dict(packed_params[len(native_params) :])
        assert set(extra) == {"query_start_loc", "verify_width"}
        for param in extra.values():
            assert param.kind is inspect.Parameter.KEYWORD_ONLY
            assert param.default is None

        # Validate CPU-level packed wrapper contracts without launching a GPU kernel.
        H, HV, K, V = 2, 4, 16, 16
        state = torch.zeros((1, HV, V, K), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="packed GDN requires"):
            gdn_packed_triton.triton_gdn_decode_packed(
                torch.zeros((2, 4, H, K), dtype=torch.bfloat16),
                torch.zeros((2, 4, H, K), dtype=torch.bfloat16),
                torch.zeros((2, 4, HV, V), dtype=torch.bfloat16),
                A_log=torch.zeros((HV,), dtype=torch.float32),
                a=torch.zeros((2, 4, HV), dtype=torch.bfloat16),
                dt_bias=torch.zeros((HV,), dtype=torch.float32),
                b=torch.zeros((2, 4, HV), dtype=torch.bfloat16),
                initial_state=state,
                initial_state_indices=torch.zeros((2,), dtype=torch.int32),
                output_state=None,
                output_state_indices=None,
                query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
                verify_width=4,
                scale=None,
                use_qk_l2norm=True,
            )

        out = gdn_packed_triton.triton_gdn_decode_packed(
            torch.zeros((1, 0, H, K), dtype=torch.bfloat16),
            torch.zeros((1, 0, H, K), dtype=torch.bfloat16),
            torch.zeros((1, 0, HV, V), dtype=torch.bfloat16),
            A_log=torch.zeros((HV,), dtype=torch.float32),
            a=torch.zeros((1, 0, HV), dtype=torch.bfloat16),
            dt_bias=torch.zeros((HV,), dtype=torch.float32),
            b=torch.zeros((1, 0, HV), dtype=torch.bfloat16),
            initial_state=state,
            initial_state_indices=torch.zeros((0,), dtype=torch.int32),
            output_state=None,
            output_state_indices=None,
            query_start_loc=torch.tensor([0], dtype=torch.int32),
            verify_width=4,
            scale=None,
            use_qk_l2norm=True,
        )
        assert out.shape == (1, 0, HV, V)


# ---------------------------------------------------------------------------
# GPU uniform-layout bitwise / numerical parity against native kernels.
# ---------------------------------------------------------------------------


def _build_sparse_sampling_inputs(
    *, bs: int, width: int, vocab: int, k: int, device: str
):
    torch.manual_seed(1234)
    pool = bs + 2
    rows = bs * width
    logits = torch.randn((rows, vocab), dtype=torch.bfloat16, device=device)
    req_pool_indices = torch.tensor([2, 0, 3][:bs], dtype=torch.int32, device=device)
    temperature_pool = torch.linspace(
        0.6, 1.3, pool, dtype=torch.float32, device=device
    )
    seed_pool = torch.arange(pool, dtype=torch.int64, device=device) * 97 + 13
    offsets_pool = torch.arange(pool, dtype=torch.int64, device=device) * 19 + 5

    q_logits = torch.randn((pool, width - 1, k), dtype=torch.float32, device=device)
    q = torch.softmax(q_logits, dim=-1).contiguous()
    q_ids = torch.randint(
        0, vocab, (pool, width - 1, k), dtype=torch.int32, device=device
    )
    # Keep candidate IDs distinct within each recorded row.
    base_ids = torch.arange(k, dtype=torch.int32, device=device)
    q_ids = ((q_ids[:, :, :1] + base_ids[None, None, :]) % vocab).contiguous()

    slot = torch.full((pool, width), -1, dtype=torch.int32, device=device)
    pos = torch.zeros((pool, width), dtype=torch.int32, device=device)
    candidates = torch.randint(0, vocab, (bs, width), dtype=torch.int32, device=device)
    for b in range(bs):
        p = int(req_pool_indices[b])
        for step in range(width - 1):
            # Leave one row without recorded q (slot=-1) to test target-only fallback.
            if b == bs - 1 and step == 1:
                continue
            lane = (b + step) % k
            slot[p, step + 1] = step
            pos[p, step + 1] = lane
            candidates[b, step + 1] = q_ids[p, step, lane]
    return (
        logits,
        req_pool_indices,
        temperature_pool,
        seed_pool,
        offsets_pool,
        candidates,
        q,
        q_ids,
        slot,
        pos,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_csr", [False, True])
def test_packed_rejection_uniform_layout_matches_native(use_csr: bool) -> None:
    from tokenspeed_kernel.ops.sampling.triton import packed_rejection, rejection

    bs, width, vocab, k = 3, 4, 2051, 8
    rows = bs * width
    (
        logits,
        req_pool_indices,
        temperature_pool,
        seed_pool,
        offsets_pool,
        candidates,
        q,
        q_ids,
        slot,
        pos,
    ) = _build_sparse_sampling_inputs(
        bs=bs, width=width, vocab=vocab, k=k, device="cuda"
    )
    scores_shape, ids_shape = rejection.verify_rows_no_filter_scratch_shape(rows, vocab)

    def run(module, **extra):
        scratch_scores = torch.empty(scores_shape, dtype=torch.float32, device="cuda")
        scratch_ids = torch.empty(ids_shape, dtype=torch.int32, device="cuda")
        row_accept = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        row_token = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        module.verify_rows_no_filter_from_pools(
            logits,
            req_pool_indices,
            temperature_pool,
            seed_pool,
            offsets_pool,
            candidates,
            q,
            q_ids,
            slot,
            pos,
            scratch_scores,
            scratch_ids,
            row_accept,
            row_token,
            num_tokens_per_req=width,
            **extra,
        )
        return row_accept, row_token

    native_accept, native_token = run(rejection)
    extra = {}
    if use_csr:
        indptr, owners = _uniform_csr(bs, width, "cuda")
        extra = {"row_owners": owners, "query_start_loc": indptr}
    packed_accept, packed_token = run(packed_rejection, **extra)

    assert torch.equal(packed_accept, native_accept)
    assert torch.equal(packed_token, native_token)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_csr", [False, True])
def test_packed_topk_topp_uniform_layout_matches_native(use_csr: bool) -> None:
    from tokenspeed_kernel.ops.sampling.triton import packed_topk_topp, topk_topp

    bs, width, vocab, k = 3, 4, 2051, 8
    rows = bs * width
    block_size, top_k_pad = 1024, 64
    num_blocks = (vocab + block_size - 1) // block_size
    (
        logits,
        req_pool_indices,
        temperature_pool,
        seed_pool,
        offsets_pool,
        candidates,
        q,
        q_ids,
        slot,
        pos,
    ) = _build_sparse_sampling_inputs(
        bs=bs, width=width, vocab=vocab, k=k, device="cuda"
    )
    pool = temperature_pool.numel()
    # Mix greedy (slot 0: top_k=1), top-k only (slot 3: top_p=1.0), and
    # top-k + top-p (slot 2: top_p=0.9) across active slots [2, 0, 3].
    top_k_pool = torch.tensor(
        [1, 16, 32, 12, 8][:pool], dtype=torch.int32, device="cuda"
    )
    top_p_pool = torch.tensor(
        [1.0, 1.0, 0.9, 1.0, 0.95][:pool], dtype=torch.float32, device="cuda"
    )

    def run(module, **extra):
        candidate_ids = torch.empty(
            (rows, num_blocks * top_k_pad), dtype=torch.int32, device="cuda"
        )
        candidate_logits = torch.empty(
            (rows, num_blocks * top_k_pad), dtype=torch.float32, device="cuda"
        )
        row_accept = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        row_token = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        module.verify_rows_top_k_top_p_from_pools(
            logits,
            req_pool_indices,
            temperature_pool,
            top_k_pool,
            top_p_pool,
            seed_pool,
            offsets_pool,
            candidate_ids,
            candidate_logits,
            candidates,
            q,
            q_ids,
            slot,
            pos,
            row_accept,
            row_token,
            block_size=block_size,
            top_k_pad=top_k_pad,
            num_tokens_per_req=width,
            **extra,
        )
        return row_accept, row_token

    native_accept, native_token = run(topk_topp)
    extra = {}
    if use_csr:
        indptr, owners = _uniform_csr(bs, width, "cuda")
        extra = {"row_owners": owners, "query_start_loc": indptr}
    packed_accept, packed_token = run(packed_topk_topp, **extra)

    assert torch.equal(packed_accept, native_accept)
    assert torch.equal(packed_token, native_token)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_gdn_uniform_layout_matches_native() -> None:
    from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp
    from tokenspeed_kernel.ops.attention.gdn import packed_triton as gdn_packed_triton

    torch.manual_seed(77)
    dev, dtype = "cuda", torch.bfloat16
    bs, width, H, HV, K, V = 3, 4, 2, 4, 64, 64
    q = torch.randn((bs, width, H, K), dtype=dtype, device=dev) * 0.2
    k = torch.randn((bs, width, H, K), dtype=dtype, device=dev) * 0.2
    v = torch.randn((bs, width, HV, V), dtype=dtype, device=dev) * 0.2
    a = torch.randn((bs, width, HV), dtype=dtype, device=dev) * 0.2
    b = torch.randn((bs, width, HV), dtype=dtype, device=dev) * 0.2
    A_log = torch.randn((HV,), dtype=torch.float32, device=dev) * 0.15
    dt_bias = torch.randn((HV,), dtype=torch.float32, device=dev) * 0.15

    bases = torch.arange(bs, dtype=torch.int32, device=dev) * (width + 1)
    grid = bases[:, None] + torch.arange(1, width + 1, dtype=torch.int32, device=dev)
    state_init = (
        torch.randn((bs * (width + 1), HV, V, K), dtype=dtype, device=dev) * 0.03
    )
    native_state = state_init.clone()
    packed_state = state_init.clone()

    native_out = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=native_state,
        initial_state_indices=bases,
        disable_state_update=False,
        output_state_indices=grid,
        tree_ancestors=None,
        pending_replay=None,
        solution="triton",
    )
    indptr, _ = _uniform_csr(bs, width, dev)
    packed_out = gdn_packed_triton.triton_gdn_decode_packed(
        q.reshape(1, bs * width, H, K),
        k.reshape(1, bs * width, H, K),
        v.reshape(1, bs * width, HV, V),
        A_log=A_log,
        a=a.reshape(1, bs * width, HV),
        dt_bias=dt_bias,
        b=b.reshape(1, bs * width, HV),
        initial_state=packed_state,
        initial_state_indices=bases,
        output_state=None,
        output_state_indices=grid,
        query_start_loc=indptr,
        verify_width=width,
        scale=None,
        use_qk_l2norm=True,
    ).view(bs, width, HV, V)

    torch.testing.assert_close(packed_out, native_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(packed_state, native_state, atol=1e-5, rtol=1e-5)
