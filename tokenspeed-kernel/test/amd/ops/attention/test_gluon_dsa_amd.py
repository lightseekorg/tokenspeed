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

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.dsa import (
    dsa_pack_fp8_sparse_kv,
    torch_dsa_paged_index_topk,
    torch_dsa_sparse_attention,
    torch_dsa_workspace_index_topk,
)
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4, is_cdna5

if not (is_cdna4() or is_cdna5()):
    pytest.skip(
        "AMD CDNA4 or CDNA5 is required for Gluon DSA tests",
        allow_module_level=True,
    )

from ops.test_attention_dsa import _pack_index_k_cache  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa import (  # noqa: E402
    dsa_decode,
    dsa_decode_projected_value,
    dsa_decode_projected_value_supported,
)
from tokenspeed_kernel.ops.attention.mla import mla_project_value  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # noqa: E402
    attention as gfx950_dsa_backend,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (  # noqa: E402
    _trim_topk_slots_for_context,
)

if is_cdna4():
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # noqa: E402
        sparse_mla as dsa_topk_backend,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
        launch_gluon_dsa_decode_gfx950 as gluon_dsa_decode,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
        launch_gluon_dsa_prefill_gfx950 as gluon_dsa_prefill,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        gluon_dsa_logical_topk_gfx950 as gluon_logical_topk_indices,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (  # noqa: E402
        launch_gluon_dsa_decode_topk_fp8_gfx950 as gluon_dsa_decode_topk_fp8,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
        launch_gluon_dsa_prefill_topk_fp8_gfx950 as gluon_dsa_prefill_topk_fp8,
    )
else:
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa import (  # noqa: E402
        attention as gfx1250_dsa_backend,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa import (  # noqa: E402
        sparse_mla as dsa_topk_backend,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.attention import (  # noqa: E402
        launch_gluon_dsa_decode_gfx1250 as gluon_dsa_decode,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.attention import (
        launch_gluon_dsa_prefill_gfx1250 as gluon_dsa_prefill,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
        gluon_dsa_logical_topk_gfx1250 as gluon_logical_topk_indices,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (  # noqa: E402
        launch_gluon_dsa_decode_topk_fp8_gfx1250 as gluon_dsa_decode_topk_fp8,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (
        launch_gluon_dsa_prefill_topk_fp8_gfx1250 as gluon_dsa_prefill_topk_fp8,
    )

torch.manual_seed(42)


@pytest.mark.parametrize(
    ("max_seqlen_k", "expected_topk"),
    ((25, 512), (608, 1024), (1537, 2048)),
)
@pytest.mark.skipif(
    not is_cdna4(),
    reason="registered-width trimming is specific to the gfx950 implementation",
)
def test_dsa_attention_trims_topk_to_registered_context_width(
    max_seqlen_k: int,
    expected_topk: int,
) -> None:
    topk_slots = torch.arange(2 * 2048, device="cuda", dtype=torch.int32).reshape(
        2, 2048
    )

    trimmed = _trim_topk_slots_for_context(topk_slots, max_seqlen_k)

    assert trimmed.shape == (2, expected_topk)
    torch.testing.assert_close(trimmed, topk_slots[:, :expected_topk])


@dataclass(frozen=True)
class _TopKDecodeCase:
    name: str
    seq_lens: tuple[int, ...]
    index_heads: int
    topk: int
    q_len_per_req: int
    seed: int
    reverse_pages: bool = False


@dataclass(frozen=True)
class _TopKPrefillCase:
    name: str
    prefix_lens: tuple[int, ...]
    extend_lens: tuple[int, ...]
    index_heads: int
    topk: int
    seed: int
    reverse_slots: bool = False


@dataclass(frozen=True)
class _DSACase:
    name: str
    mode: str
    kv_layout: str
    topk: int
    seed: int
    num_heads: int = 8
    qk_nope_head_dim: int = 192
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    q_len_per_req: int = 1
    visible_lens: tuple[int, ...] | None = None
    topk_lens: tuple[int, ...] | None = None
    prefix_lens: tuple[int, ...] | None = None
    extend_lens: tuple[int, ...] | None = None


_GLM52_TOPK_DECODE_CASES = (
    _TopKDecodeCase(
        "decode_batch_mixed_512",
        seq_lens=(128, 257, 511, 1024),
        index_heads=2,
        topk=512,
        q_len_per_req=1,
        seed=101,
    ),
    _TopKDecodeCase(
        "decode_q3_boundary_512",
        seq_lens=(510, 511, 512, 1022, 1023, 1024),
        index_heads=2,
        topk=512,
        q_len_per_req=3,
        seed=102,
    ),
    _TopKDecodeCase(
        "decode_long_1024",
        seq_lens=(2048, 3072, 4096),
        index_heads=4,
        topk=1024,
        q_len_per_req=1,
        seed=103,
    ),
    _TopKDecodeCase(
        "decode_long_2048",
        seq_lens=(1536, 4096),
        index_heads=2,
        topk=2048,
        q_len_per_req=1,
        seed=104,
    ),
    _TopKDecodeCase(
        "decode_trivial_q2_2048",
        seq_lens=(511,),
        index_heads=2,
        topk=2048,
        q_len_per_req=2,
        seed=105,
        reverse_pages=True,
    ),
    _TopKDecodeCase(
        "decode_persistent_q2_2048",
        seq_lens=(131071,),
        index_heads=2,
        topk=2048,
        q_len_per_req=2,
        seed=106,
        reverse_pages=True,
    ),
    # Seven draft tokens verify as eight rows per request.
    _TopKDecodeCase(
        "decode_q8_boundary_1024",
        seq_lens=(1024, 1030, 1031, 2048, 4096),
        index_heads=4,
        topk=1024,
        q_len_per_req=8,
        seed=107,
    ),
)


_GLM52_TOPK_PREFILL_CASES = (
    _TopKPrefillCase(
        "prefill_short_512",
        prefix_lens=(64, 128),
        extend_lens=(16, 32),
        index_heads=2,
        topk=512,
        seed=201,
    ),
    _TopKPrefillCase(
        "prefill_chunk_512",
        prefix_lens=(512, 1024),
        extend_lens=(32, 32),
        index_heads=2,
        topk=512,
        seed=202,
    ),
    _TopKPrefillCase(
        "prefill_mixed_1024",
        prefix_lens=(256, 1024, 1536),
        extend_lens=(16, 24, 16),
        index_heads=4,
        topk=1024,
        seed=203,
    ),
    _TopKPrefillCase(
        "prefill_long_2048",
        prefix_lens=(1536, 2048),
        extend_lens=(16, 16),
        index_heads=2,
        topk=2048,
        seed=204,
    ),
    _TopKPrefillCase(
        "prefill_persistent_2048",
        prefix_lens=(65535, 65533),
        extend_lens=(1, 2),
        index_heads=2,
        topk=2048,
        seed=205,
        reverse_slots=True,
    ),
)


# The gfx950 packed sparse kernel takes the head count, top-k width, scale and
# latent rank as compile-time values and unrolls its loop over the rank, so
# each rank-512 shape takes minutes to compile. The rank-512 sparse cases share
# one shape: 8 heads and a 512-wide selection, to which the first prompt's
# 2048-wide selection is trimmed. The 1024-wide cases run at rank 128.
_GLM52_DSA_CASES = (
    _DSACase(
        "decode_sparse_mixed_512",
        mode="decode",
        kv_layout="sparse",
        topk=512,
        visible_lens=(128, 257, 512, 1024),
        topk_lens=(64, 257, 512, 384),
        seed=301,
    ),
    _DSACase(
        "decode_dense_q3_512",
        mode="decode",
        kv_layout="dense",
        topk=512,
        q_len_per_req=3,
        visible_lens=(512, 513, 514, 1024, 1025, 1026),
        topk_lens=(128, 256, 512, 300, 511, 64),
        seed=302,
    ),
    _DSACase(
        "decode_dense_q8_512",
        mode="decode",
        kv_layout="dense",
        topk=512,
        q_len_per_req=8,
        visible_lens=tuple(range(505, 513)) + tuple(range(1019, 1027)),
        topk_lens=(1, 64, 128, 256, 300, 448, 511, 512) * 2,
        seed=307,
    ),
    _DSACase(
        "decode_sparse_long_1024",
        mode="decode",
        kv_layout="sparse",
        topk=1024,
        kv_lora_rank=128,
        visible_lens=(2048, 3072, 4096),
        topk_lens=(640, 1024, 777),
        seed=303,
    ),
    _DSACase(
        "decode_dense_long_2048",
        mode="decode",
        kv_layout="dense",
        topk=2048,
        visible_lens=(2048, 4096),
        topk_lens=(1536, 2048),
        seed=304,
    ),
    _DSACase(
        "prefill_sparse_short_512",
        mode="prefill",
        kv_layout="sparse",
        topk=512,
        prefix_lens=(64, 128),
        extend_lens=(8, 8),
        topk_lens=(
            32,
            64,
            96,
            128,
            48,
            80,
            112,
            136,
            33,
            65,
            97,
            129,
            49,
            81,
            113,
            136,
        ),
        seed=305,
    ),
    _DSACase(
        "prefill_dense_chunk_512",
        mode="prefill",
        kv_layout="dense",
        topk=512,
        prefix_lens=(512, 1024),
        extend_lens=(8, 8),
        topk_lens=(
            128,
            192,
            256,
            320,
            384,
            448,
            512,
            256,
            96,
            160,
            224,
            288,
            352,
            416,
            480,
            512,
        ),
        seed=306,
    ),
    _DSACase(
        "prefill_sparse_mixed_1024",
        mode="prefill",
        kv_layout="sparse",
        topk=1024,
        kv_lora_rank=128,
        prefix_lens=(256, 1024, 1536),
        extend_lens=(4, 6, 4),
        topk_lens=(
            128,
            256,
            384,
            260,
            512,
            640,
            768,
            896,
            1024,
            768,
            512,
            1024,
            768,
            1024,
        ),
        seed=307,
    ),
    _DSACase(
        "prefill_dense_long_2048",
        mode="prefill",
        kv_layout="dense",
        topk=2048,
        prefix_lens=(1536, 2048),
        extend_lens=(4, 4),
        topk_lens=(512, 1024, 1536, 1539, 1024, 1536, 2048, 2048),
        seed=308,
    ),
    _DSACase(
        "prefill_sparse_first_prompt_2048",
        mode="prefill",
        kv_layout="sparse",
        topk=2048,
        prefix_lens=(0,),
        extend_lens=(25,),
        topk_lens=tuple(range(1, 26)),
        seed=309,
    ),
)


def _generator(device: str, seed: int) -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def _randn_bf16(
    shape: Sequence[int],
    *,
    device: str,
    generator: torch.Generator,
    scale: float = 0.25,
) -> torch.Tensor:
    return (
        torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
        * scale
    ).to(torch.bfloat16)


def _normal_weights(
    shape: Sequence[int],
    *,
    device: str,
    generator: torch.Generator,
) -> torch.Tensor:
    logits = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    return torch.softmax(logits, dim=-1).contiguous()


def _split_bf16_weights(
    tokens: int,
    heads: int,
    *,
    device: str,
    generator: torch.Generator,
) -> torch.Tensor:
    backing = _randn_bf16(
        (tokens, 128 + heads),
        device=device,
        generator=generator,
    )
    weights = backing[:, 128:]
    assert not weights.is_contiguous()
    return weights


def _round_up_to_page(slots: int, page_size: int) -> int:
    return int(math.ceil(slots / page_size) * page_size)


def _make_decode_block_table(
    seq_lens: Sequence[int],
    page_size: int,
    device: str,
) -> tuple[torch.Tensor, int]:
    max_pages = max(math.ceil(seq_len / page_size) for seq_len in seq_lens)
    pages = torch.arange(
        len(seq_lens) * max_pages, device=device, dtype=torch.int32
    ).reshape(len(seq_lens), max_pages)
    return pages, int(len(seq_lens) * max_pages * page_size)


def _make_prefill_workspace(
    prefix_lens: Sequence[int],
    extend_lens: Sequence[int],
    *,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[range]]:
    kv_workspace_slots: list[int] = []
    row_starts: list[int] = []
    row_ends: list[int] = []
    visible_ranges: list[range] = []
    cursor = 0
    for prefix_len, extend_len in zip(prefix_lens, extend_lens, strict=True):
        req_start = cursor
        seq_len = int(prefix_len) + int(extend_len)
        kv_workspace_slots.extend(range(req_start, req_start + seq_len))
        for query_offset in range(int(extend_len)):
            visible_end = req_start + int(prefix_len) + query_offset + 1
            row_starts.append(req_start)
            row_ends.append(visible_end)
            visible_ranges.append(range(req_start, visible_end))
        cursor += seq_len

    return (
        torch.tensor(kv_workspace_slots, device=device, dtype=torch.int64),
        torch.tensor(row_starts, device=device, dtype=torch.int32),
        torch.tensor(row_ends, device=device, dtype=torch.int32),
        visible_ranges,
    )


def _assert_topk_matches(
    actual: torch.Tensor,
    actual_lens: torch.Tensor,
    expected: torch.Tensor,
    expected_lens: torch.Tensor,
    candidate_ids_and_scores: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    torch.testing.assert_close(actual_lens.cpu(), expected_lens.cpu())
    for token in range(actual.shape[0]):
        count = int(expected_lens[token].item())
        candidate_ids, candidate_scores = candidate_ids_and_scores[token]
        actual_ids = actual[token, :count].long()
        assert torch.unique(actual_ids).numel() == count
        sorted_ids, order = torch.sort(candidate_ids)
        locations = torch.searchsorted(sorted_ids, actual_ids)
        assert (locations < sorted_ids.numel()).all()
        torch.testing.assert_close(sorted_ids[locations], actual_ids)
        actual_selected = torch.sort(actual[token, :count].cpu()).values
        expected_selected = torch.sort(expected[token, :count].cpu()).values
        if not torch.equal(actual_selected, expected_selected):
            # Per-head ReLU can create exact zero-score ties at the cutoff.
            actual_only = actual_ids[~torch.isin(actual_ids, expected[token, :count])]
            expected_only = expected[token, :count].long()[
                ~torch.isin(expected[token, :count], actual_ids)
            ]
            assert actual_only.numel() == expected_only.numel()
            cutoff = torch.topk(candidate_scores, count).values[-1]
            for tied_ids in (actual_only, expected_only):
                tied_locations = torch.searchsorted(sorted_ids, tied_ids)
                tied_scores = candidate_scores[order[tied_locations]]
                torch.testing.assert_close(
                    tied_scores,
                    torch.full_like(tied_scores, cutoff),
                    rtol=0.0,
                    atol=0.0,
                )
        assert (actual[token, count:] == -1).all()


@pytest.mark.parametrize(
    "case",
    _GLM52_TOPK_DECODE_CASES,
    ids=lambda case: case.name,
)
def test_dsa_decode_topk_fp8_glm52_cases(case: _TopKDecodeCase) -> None:
    device = "cuda"
    page_size = 64
    head_dim = 128
    softmax_scale = head_dim**-0.5
    gen = _generator(device, case.seed)
    block_table, num_slots = _make_decode_block_table(case.seq_lens, page_size, device)
    if case.reverse_pages:
        block_table = block_table.flip(1).contiguous()
    tokens = len(case.seq_lens) * case.q_len_per_req
    q = _randn_bf16(
        (tokens, case.index_heads, head_dim),
        device=device,
        generator=gen,
    )
    weights = _normal_weights((tokens, case.index_heads), device=device, generator=gen)
    packed_index_k, index_k = _pack_index_k_cache(
        _randn_bf16((num_slots, head_dim), device=device, generator=gen),
        page_size,
    )
    seq_lens = torch.tensor(case.seq_lens, device=device, dtype=torch.int32)

    topk_slots, topk_lens = gluon_dsa_decode_topk_fp8(
        q,
        weights,
        seq_lens,
        block_table,
        page_size=page_size,
        topk=case.topk,
        softmax_scale=softmax_scale,
        seq_lens_2d=seq_lens.unsqueeze(1).expand(-1, case.q_len_per_req),
        q_len_per_req=case.q_len_per_req,
        index_k_cache=packed_index_k,
    )
    expected_slots, expected_lens, candidate_ids_and_scores = (
        torch_dsa_paged_index_topk(
            q,
            weights,
            index_k,
            seq_lens,
            block_table,
            page_size=page_size,
            topk=case.topk,
            softmax_scale=softmax_scale,
            q_len_per_req=case.q_len_per_req,
        )
    )

    _assert_topk_matches(
        topk_slots,
        topk_lens,
        expected_slots,
        expected_lens,
        candidate_ids_and_scores,
    )


@pytest.mark.parametrize(
    "case",
    _GLM52_TOPK_PREFILL_CASES,
    ids=lambda case: case.name,
)
def test_dsa_prefill_topk_fp8_glm52_cases(case: _TopKPrefillCase) -> None:
    device = "cuda"
    page_size = 64
    head_dim = 128
    softmax_scale = head_dim**-0.5
    gen = _generator(device, case.seed)
    kv_workspace_slots, row_starts, row_ends, _ = _make_prefill_workspace(
        case.prefix_lens, case.extend_lens, device=device
    )
    if case.reverse_slots:
        kv_workspace_slots = kv_workspace_slots.flip(0).contiguous()
    num_tokens = int(sum(case.extend_lens))
    num_slots = _round_up_to_page(int(kv_workspace_slots.numel()), page_size)
    q = _randn_bf16(
        (num_tokens, case.index_heads, head_dim),
        device=device,
        generator=gen,
    )
    weights = _normal_weights(
        (num_tokens, case.index_heads), device=device, generator=gen
    )
    packed_index_k, index_k = _pack_index_k_cache(
        _randn_bf16((num_slots, head_dim), device=device, generator=gen),
        page_size,
    )

    workspace_indices, topk_lens = gluon_dsa_prefill_topk_fp8(
        q,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        topk=case.topk,
        softmax_scale=softmax_scale,
        index_k_cache=packed_index_k,
        page_size=page_size,
    )
    expected_indices, expected_lens, candidate_ids_and_scores = (
        torch_dsa_workspace_index_topk(
            q,
            weights,
            index_k,
            kv_workspace_slots,
            row_starts,
            row_ends,
            topk=case.topk,
            softmax_scale=softmax_scale,
        )
    )

    _assert_topk_matches(
        workspace_indices,
        topk_lens,
        expected_indices,
        expected_lens,
        candidate_ids_and_scores,
    )


# Graph replay reruns the eager launch, so one length of each kind covers both.
if is_cdna4():
    _BF16_SPLIT_WEIGHT_DECODE_CASES = ((8192, False), (16384, True))
else:
    _BF16_SPLIT_WEIGHT_DECODE_CASES = ((49152, False), (49153, True))


@pytest.mark.parametrize(
    ("seq_len", "capture_graph"),
    _BF16_SPLIT_WEIGHT_DECODE_CASES,
    ids=("short-eager", "long-graph"),
)
def test_dsa_decode_topk_fp8_accepts_glm52_bf16_split_weights(
    seq_len: int,
    capture_graph: bool,
) -> None:
    device = "cuda"
    page_size = 64
    head_dim = 128
    index_heads = 32
    topk = 2048
    q_len_per_req = 2
    gen = _generator(device, 107)
    block_table, num_slots = _make_decode_block_table((seq_len,), page_size, device)
    q = _randn_bf16(
        (q_len_per_req, index_heads, head_dim),
        device=device,
        generator=gen,
    )
    weights = _split_bf16_weights(
        q_len_per_req,
        index_heads,
        device=device,
        generator=gen,
    )
    packed_index_k, index_k = _pack_index_k_cache(
        _randn_bf16((num_slots, head_dim), device=device, generator=gen),
        page_size,
    )
    seq_lens = torch.tensor((seq_len,), device=device, dtype=torch.int32)

    topk_slots = torch.empty((q_len_per_req, topk), device=device, dtype=torch.int32)
    topk_lens = torch.empty((q_len_per_req,), device=device, dtype=torch.int32)

    def invoke() -> None:
        gluon_dsa_decode_topk_fp8(
            q,
            weights,
            seq_lens,
            block_table,
            page_size=page_size,
            topk=topk,
            softmax_scale=head_dim**-0.5 * index_heads**-0.5,
            q_len_per_req=q_len_per_req,
            index_k_cache=packed_index_k,
            out=topk_slots,
            lens_out=topk_lens,
        )

    invoke()
    torch.cuda.synchronize()
    if capture_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            invoke()
        graph.replay()
        torch.cuda.synchronize()
    expected_slots, expected_lens, candidate_ids_and_scores = (
        torch_dsa_paged_index_topk(
            q,
            weights,
            index_k,
            seq_lens,
            block_table,
            page_size=page_size,
            topk=topk,
            softmax_scale=head_dim**-0.5 * index_heads**-0.5,
            q_len_per_req=q_len_per_req,
        )
    )

    _assert_topk_matches(
        topk_slots,
        topk_lens,
        expected_slots,
        expected_lens,
        candidate_ids_and_scores,
    )


def test_dsa_prefill_topk_fp8_accepts_glm52_bf16_split_weights() -> None:
    device = "cuda"
    page_size = 64
    head_dim = 128
    index_heads = 32
    topk = 2048
    gen = _generator(device, 206)
    workspace, row_starts, row_ends, _ = _make_prefill_workspace(
        (4094,), (2,), device=device
    )
    num_tokens = 2
    num_slots = _round_up_to_page(int(workspace.numel()), page_size)
    q = _randn_bf16(
        (num_tokens, index_heads, head_dim),
        device=device,
        generator=gen,
    )
    weights = _split_bf16_weights(
        num_tokens,
        index_heads,
        device=device,
        generator=gen,
    )
    packed_index_k, index_k = _pack_index_k_cache(
        _randn_bf16((num_slots, head_dim), device=device, generator=gen),
        page_size,
    )

    workspace_indices, topk_lens = gluon_dsa_prefill_topk_fp8(
        q,
        weights,
        workspace,
        row_starts,
        row_ends,
        topk=topk,
        softmax_scale=head_dim**-0.5 * index_heads**-0.5,
        index_k_cache=packed_index_k,
        page_size=page_size,
    )
    expected_indices, expected_lens, candidate_ids_and_scores = (
        torch_dsa_workspace_index_topk(
            q,
            weights,
            index_k,
            workspace,
            row_starts,
            row_ends,
            topk=topk,
            softmax_scale=head_dim**-0.5 * index_heads**-0.5,
        )
    )

    _assert_topk_matches(
        workspace_indices,
        topk_lens,
        expected_indices,
        expected_lens,
        candidate_ids_and_scores,
    )


def test_dsa_prefill_topk_keeps_late_values_above_threshold() -> None:
    cols = 16384
    topk = 2048
    logits = torch.full((1, cols), -10.0, device="cuda", dtype=torch.float32)
    equal_indices = torch.arange(0, 32, device="cuda", dtype=torch.int32)
    greater_indices = torch.cat(
        (
            torch.arange(
                4096,
                4096 + topk - 2,
                device="cuda",
                dtype=torch.int32,
            ),
            torch.tensor([cols - 3], device="cuda", dtype=torch.int32),
        )
    )
    logits[0, equal_indices.long()] = 1.0
    logits[0, greater_indices.long()] = 2.0
    row_starts = torch.zeros((1,), device="cuda", dtype=torch.int32)
    row_ends = torch.full((1,), cols, device="cuda", dtype=torch.int32)
    out = torch.empty((1, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((1,), device="cuda", dtype=torch.int32)

    dsa_topk_backend._dsa_topk_indices(
        logits,
        row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
    )

    selected_set = set(out[0].cpu().tolist())
    assert selected_set.issuperset(set(greater_indices.cpu().tolist()))
    assert len(selected_set.intersection(set(equal_indices.cpu().tolist()))) == 1
    torch.testing.assert_close(lens_out.cpu(), torch.tensor([topk], dtype=torch.int32))


# The wide plan compacts its first pass's bucket from 65536 columns.
@pytest.mark.parametrize("cols", (16384, 40960, 73728))
def test_dsa_prefill_topk_selects_largest_values_on_ragged_rows(cols: int) -> None:
    topk = 2048
    gen = _generator("cuda", cols)
    noise = torch.randn((4, cols), device="cuda", generator=gen)
    logits = torch.stack(
        (
            noise[0],
            noise[1],
            torch.round(noise[2] * 4) / 4,
            1.0 + 0.01 * noise[3],
            noise[0].flip(0),
        )
    ).contiguous()
    row_starts = torch.tensor([0, 1000, 0, 7, 5], device="cuda", dtype=torch.int32)
    row_ends = torch.tensor(
        [cols, cols - 77, cols, cols, 5 + topk + 1], device="cuda", dtype=torch.int32
    )
    rows = logits.shape[0]
    out = torch.empty((rows, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)

    dsa_topk_backend._dsa_topk_indices(
        logits,
        row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
    )

    torch.testing.assert_close(
        lens_out.cpu(), torch.full((rows,), topk, dtype=torch.int32)
    )
    for row in range(rows):
        start, end = int(row_starts[row]), int(row_ends[row])
        selected = out[row].long()
        assert torch.unique(selected).numel() == topk
        assert ((selected >= start) & (selected < end)).all()
        expected = torch.topk(logits[row, start:end], topk).values
        torch.testing.assert_close(
            torch.sort(logits[row, selected], descending=True).values,
            expected,
            rtol=0.0,
            atol=0.0,
        )


def _check_prefill_topk_selection(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    topk: int,
) -> None:
    lengths = (row_ends - row_starts).clamp_min(0).tolist()
    torch.testing.assert_close(
        lens_out.cpu(), torch.tensor([min(n, topk) for n in lengths], dtype=torch.int32)
    )
    for row, length in enumerate(lengths):
        start = int(row_starts[row])
        selected = out[row, : min(length, topk)].long()
        assert torch.unique(selected).numel() == selected.numel()
        assert ((selected >= start) & (selected < start + length)).all()
        assert (out[row, min(length, topk) :] == -1).all()
        torch.testing.assert_close(
            torch.sort(logits[row, selected], descending=True).values,
            torch.topk(logits[row, start : start + length], min(length, topk)).values,
            rtol=0.0,
            atol=0.0,
        )


def _sampled_topk_logits(
    distribution: str, rows: int, cols: int, gen: torch.Generator
) -> torch.Tensor:
    if distribution == "recent":
        # Scores rising toward the newest keys.
        return _multi_cta_topk_logits("spread", rows, cols, gen) + torch.linspace(
            0.0, 3.0, cols, device="cuda"
        )
    if distribution == "clustered":
        # Dense runs of large scores, which a sparse sample sees only in part.
        logits = _multi_cta_topk_logits("spread", rows, cols, gen)
        starts = torch.randint(0, cols - 1024, (rows, 6), device="cuda", generator=gen)
        columns = (starts.unsqueeze(-1) + torch.arange(1024, device="cuda")).flatten(1)
        return logits.scatter_add_(
            1, columns, torch.full(columns.shape, 2.5, device="cuda")
        )
    return _multi_cta_topk_logits(distribution, rows, cols, gen)


@pytest.mark.skipif(not is_cdna4(), reason="the sampled prefill top-k is gfx950's")
@pytest.mark.parametrize(
    "distribution",
    ("spread", "crowded", "one_prefix", "integers", "ulp_ties", "recent", "clustered"),
)
def test_dsa_prefill_sampled_topk_selects_largest_values_on_ragged_rows(
    distribution: str,
) -> None:
    topk = 2048
    cols = 98304
    cap = dsa_topk_backend._SAMPLED_TOPK_CAP
    min_len = dsa_topk_backend._SAMPLED_TOPK_MIN_LEN
    # At most topk keys, rows that are their own list, rows too short to
    # sample, the shortest sampled rows (overlapping middle lines), long rows.
    lengths = (1500, topk + 1, cap, cap + 1, min_len - 1, min_len, 21503)
    lengths += (cols - 77, cols - 5)
    starts = (0, 100, 7, 0, 3, 0, 1000, 0, 5)
    rows = len(lengths)
    gen = _generator("cuda", cols + len(distribution))
    logits = _sampled_topk_logits(distribution, rows, cols, gen)
    row_starts = torch.tensor(starts, device="cuda", dtype=torch.int32)
    row_ends = row_starts + torch.tensor(lengths, device="cuda", dtype=torch.int32)
    out = torch.empty((rows, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)

    dsa_topk_backend._dsa_sampled_topk_indices(
        logits,
        row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
        compile_only=False,
    )

    _check_prefill_topk_selection(logits, row_starts, row_ends, out, lens_out, topk)


@pytest.mark.skipif(not is_cdna4(), reason="the sampled prefill top-k is gfx950's")
@pytest.mark.parametrize("placement", ("on_sampled_lines", "between_sampled_lines"))
def test_dsa_prefill_sampled_topk_falls_back_when_the_sample_misjudges_the_row(
    placement: str,
) -> None:
    # Large scores only where the sample looks pass fewer than topk keys; only
    # where it does not, more than CAP. Both rows take the exact radix.
    topk = 2048
    cols = 98304
    head = dsa_topk_backend._SAMPLED_TOPK_HEAD
    lines = dsa_topk_backend._SAMPLED_TOPK_MID_BLOCKS
    middle = cols - head - dsa_topk_backend._SAMPLED_TOPK_TAIL
    stride = (middle - 16) // (lines - 1)
    line_starts = head + ((torch.arange(lines) * stride) & -4)
    if placement == "on_sampled_lines":
        columns = line_starts[:400]
    else:
        columns = (line_starts[:500, None] + 16 + torch.arange(4)).flatten()
    gen = _generator("cuda", 41)
    logits = torch.randn((1, cols), device="cuda", generator=gen)
    logits[0, columns.cuda()] = 10.0 + torch.rand(
        columns.numel(), device="cuda", generator=gen
    )
    row_starts = torch.zeros((1,), device="cuda", dtype=torch.int32)
    row_ends = torch.full((1,), cols, device="cuda", dtype=torch.int32)
    out = torch.empty((1, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((1,), device="cuda", dtype=torch.int32)

    dsa_topk_backend._dsa_sampled_topk_indices(
        logits,
        row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
        compile_only=False,
    )

    _check_prefill_topk_selection(logits, row_starts, row_ends, out, lens_out, topk)


@pytest.mark.skipif(not is_cdna4(), reason="the sampled prefill top-k is gfx950's")
def test_dsa_prefill_topk_warmup_covers_the_sampled_kernel() -> None:
    # Startup warms from one narrow batch; wide batches with fewer and more
    # rows than CUs then sample at both residencies without compiling.
    topk = 2048
    gen = _generator("cuda", 29)

    def run(shape: tuple[int, int], warm_variants: bool = False) -> None:
        rows, cols = shape
        logits = torch.randn((rows, cols), device="cuda", generator=gen)
        row_starts = torch.zeros((rows,), device="cuda", dtype=torch.int32)
        row_ends = torch.full((rows,), cols, device="cuda", dtype=torch.int32)
        out = torch.empty((rows, topk), device="cuda", dtype=torch.int32)
        lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
        dsa_topk_backend._dsa_topk_indices(
            logits,
            row_starts,
            row_ends,
            topk=topk,
            out=out,
            lens_out=lens_out,
            warm_variants=warm_variants,
        )
        _check_prefill_topk_selection(
            logits[:2], row_starts[:2], row_ends[:2], out[:2], lens_out[:2], topk
        )

    cus = torch.cuda.get_device_properties(0).multi_processor_count
    assert_warmup_covers(
        (dsa_topk_backend._dsa_sampled_topk_kernel,),
        lambda: run((4, 8192), warm_variants=True),
        run,
        ((40, 98304), (cus + 8, 65536)),
    )


@pytest.mark.skipif(not is_cdna4(), reason="the prefill radix top-k plans are gfx950's")
def test_dsa_prefill_topk_reuses_its_kernels_across_row_tiles() -> None:
    """A long prefill selects in row tiles: the tile's row count sets the
    persistent kernel's workgroups per row and the one-workgroup kernels'
    residency, the logits width follows the prefix, and each tile passes its
    slice of the row bounds and lengths at any row offset. After the startup
    warmup none of these may compile a new kernel."""
    topk = 2048

    def run(rows: int, cols: int, offset: int, warm_variants: bool = False) -> None:
        gen = _generator("cuda", rows * 7 + cols + offset)
        # Distinct values, so each row's top-k set is unique.
        order = torch.randperm(rows * cols, device="cuda", generator=gen)
        logits = (order.view(rows, cols).float() / (rows * cols)).contiguous()
        total = offset + rows
        row_starts = torch.randint(
            0, 1000, (total,), device="cuda", dtype=torch.int32, generator=gen
        )
        row_ends = cols - torch.randint(
            0, 1000, (total,), device="cuda", dtype=torch.int32, generator=gen
        )
        out = torch.empty((total, topk), device="cuda", dtype=torch.int32)
        lens_out = torch.empty((total,), device="cuda", dtype=torch.int32)
        dsa_topk_backend._dsa_topk_indices(
            logits,
            row_starts[offset:],
            row_ends[offset:],
            topk=topk,
            out=out[offset:],
            lens_out=lens_out[offset:],
            warm_variants=warm_variants,
        )
        assert (lens_out[offset:] == topk).all()
        for row in range(rows):
            start = int(row_starts[offset + row])
            end = int(row_ends[offset + row])
            expected = torch.topk(logits[row, start:end], topk).indices + start
            assert torch.equal(
                torch.sort(out[offset + row].long()).values,
                torch.sort(expected).values,
            )

    device = torch.device("cuda")
    # The persistent kernel's workgroups per row follow the tile's rows.
    persistent = [(4, 300032), (16, 300016), (40, 300000)]
    groups = {
        dsa_topk_backend._dsa_topk_plan(
            rows, cols, topk, device, is_decode=False
        ).groups_per_row
        for rows, cols in persistent
    }
    assert len(groups) == len(persistent)
    # One-workgroup plans with more and fewer rows than CUs: the wide rows
    # take the sampled kernel, the narrow ones the radix kernel.
    oneblock = [(300, 100000), (37, 100007), (300, 60000), (37, 60011)]
    for rows, cols in oneblock:
        plan = dsa_topk_backend._dsa_topk_plan(
            rows, cols, topk, device, is_decode=False
        )
        assert plan.kind == "oneblock"
    run(8, 300032, 0, warm_variants=True)
    with assert_no_triton_compile(
        dsa_topk_backend._dsa_persistent_radix_topk_kernel,
        dsa_topk_backend._dsa_oneblock_manual_radix_topk_kernel,
        dsa_topk_backend._dsa_sampled_topk_kernel,
    ):
        for (rows, cols), offset in zip(persistent + oneblock, (1, 3, 2, 5, 1, 4, 2)):
            run(rows, cols, offset)


def test_dsa_decode_topk_keeps_late_values_above_threshold() -> None:
    page_size = 64
    cols = 16384
    topk = 2048
    logits = torch.full((1, cols), -10.0, device="cuda", dtype=torch.float32)
    equal_indices = torch.arange(0, 32, device="cuda", dtype=torch.int32)
    greater_indices = torch.cat(
        (
            torch.arange(
                4096,
                4096 + topk - 2,
                device="cuda",
                dtype=torch.int32,
            ),
            torch.tensor([cols - 3], device="cuda", dtype=torch.int32),
        )
    )
    logits[0, equal_indices.long()] = 1.0
    logits[0, greater_indices.long()] = 2.0
    seq_lens = torch.full((1,), cols, device="cuda", dtype=torch.int32)
    block_table = torch.arange(
        cols // page_size,
        device="cuda",
        dtype=torch.int32,
    ).reshape(1, -1)
    out = torch.empty((1, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((1,), device="cuda", dtype=torch.int32)

    dsa_topk_backend._dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=page_size,
        topk=topk,
        out=out,
        lens_out=lens_out,
    )

    selected_set = set(out[0].cpu().tolist())
    assert selected_set.issuperset(set(greater_indices.cpu().tolist()))
    assert len(selected_set.intersection(set(equal_indices.cpu().tolist()))) == 1
    torch.testing.assert_close(lens_out.cpu(), torch.tensor([topk], dtype=torch.int32))


@pytest.mark.parametrize("tied_keys", (10, 200), ids=("few_ties", "many_ties"))
def test_dsa_decode_topk_orders_keys_sharing_the_threshold_prefix(
    tied_keys: int,
) -> None:
    # The k-th value is among keys one ulp apart, tied on 24 bits, ordered by low bits.
    page_size = 64
    cols = 16384
    topk = 2048
    taken_from_ties = 3
    gen = _generator("cuda", tied_keys)
    tied_values = (
        (torch.arange(tied_keys, dtype=torch.int32) + 0x3F800001)
        .view(torch.float32)
        .cuda()
    )
    values = torch.cat(
        (
            torch.full((topk - taken_from_ties,), 5.0, device="cuda"),
            tied_values,
            -10.0
            - torch.rand(
                (cols - topk + taken_from_ties - tied_keys,),
                device="cuda",
                generator=gen,
            ),
        )
    )
    logits = values[torch.randperm(cols, device="cuda", generator=gen)][None, :]
    seq_lens = torch.full((1,), cols, device="cuda", dtype=torch.int32)
    block_table = torch.arange(
        cols // page_size, device="cuda", dtype=torch.int32
    ).reshape(1, -1)
    out = torch.empty((1, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((1,), device="cuda", dtype=torch.int32)

    dsa_topk_backend._dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=page_size,
        topk=topk,
        out=out,
        lens_out=lens_out,
    )

    selected = out[0].long()
    assert torch.unique(selected).numel() == topk
    torch.testing.assert_close(
        torch.sort(logits[0, selected], descending=True).values,
        torch.topk(logits[0], topk).values,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(lens_out.cpu(), torch.tensor([topk], dtype=torch.int32))


# Indexer logits crowd few exponents, so the first radix pass fills one or two buckets.
_DECODE_TOPK_DISTRIBUTIONS = {
    "spread": (1.0, 0.0),
    "crowded": (0.5, -30.0),
    "one_prefix": (0.01, 1.5),
    "shifted": (0.05, 0.5),
}


# Every q_len_per_req and row alignment (both compiled) with each distribution.
@pytest.mark.parametrize(
    ("q_len_per_req", "row_pad", "distribution"),
    [
        pytest.param(1, 0, "spread", id="1-aligned_rows-spread"),
        pytest.param(1, 0, "one_prefix", id="1-aligned_rows-one_prefix"),
        pytest.param(1, 1, "crowded", id="1-unaligned_rows-crowded"),
        pytest.param(4, 0, "one_prefix", id="4-aligned_rows-one_prefix"),
        pytest.param(4, 1, "crowded", id="4-unaligned_rows-crowded"),
    ],
)
def test_dsa_decode_topk_selects_largest_values_on_ragged_rows(
    q_len_per_req: int, row_pad: int, distribution: str
) -> None:
    page_size = 64
    topk = 2048
    max_pages = 512
    cols = max_pages * page_size
    # Exact tiles, tile plus tail, tails off a 4-element boundary, tail-only, <= topk.
    length_sets = (
        (32768, 24581, 16383, 8197, 4099, 2050),
        (32765, 16384, 24579, 12290, 8191, 2049),
    )
    reqs = len(length_sets[0])
    rows = reqs * q_len_per_req
    gen = _generator("cuda", cols + q_len_per_req)
    scale, shift = _DECODE_TOPK_DISTRIBUTIONS[distribution]
    storage = (
        torch.randn(
            (rows, cols + row_pad), device="cuda", generator=gen, dtype=torch.float32
        )
        * scale
        + shift
    )
    logits = storage[:, :cols]
    block_table = torch.stack(
        [torch.randperm(max_pages, device="cuda", generator=gen) for _ in range(reqs)]
    ).to(torch.int32)
    logical_page = torch.argsort(block_table.long(), dim=1)
    out = torch.empty((rows, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)

    def check(lengths: Sequence[int]) -> None:
        seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        row_lens = [
            seq_len - (q_len_per_req - 1) + offset
            for seq_len in lengths
            for offset in range(q_len_per_req)
        ]
        values = storage[:, :cols].clone()
        for row, row_len in enumerate(row_lens):
            # Padding that a selection must never reach.
            logits[row, row_len:] = float("inf")
        dsa_topk_backend._dsa_topk_indices(
            logits,
            seq_lens,
            seq_lens,
            block_table=block_table,
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len_per_req,
            out=out,
            lens_out=lens_out,
        )
        torch.testing.assert_close(
            lens_out.cpu(),
            torch.tensor([min(n, topk) for n in row_lens], dtype=torch.int32),
        )
        for row, row_len in enumerate(row_lens):
            req = row // q_len_per_req
            slots = out[row, : min(row_len, topk)].long()
            logical = (
                logical_page[req, slots // page_size] * page_size + slots % page_size
            )
            assert torch.unique(logical).numel() == logical.numel()
            assert (logical < row_len).all()
            torch.testing.assert_close(
                torch.sort(values[row, logical], descending=True).values,
                torch.topk(values[row, :row_len], min(row_len, topk)).values,
                rtol=0.0,
                atol=0.0,
            )
        storage[:, :cols] = values

    check(length_sets[0])
    compile_kernels = (
        (
            dsa_topk_backend._dsa_oneblock_manual_radix_topk_kernel,
            dsa_topk_backend._dsa_multi_cta_histogram_kernel,
            dsa_topk_backend._dsa_multi_cta_select_kernel,
            dsa_topk_backend._dsa_sampled_multi_cta_topk_kernel,
        )
        if is_cdna4()
        else (
            dsa_topk_backend._dsa_split_topk_histogram_kernel,
            dsa_topk_backend._dsa_split_topk_select_kernel,
        )
    )
    with assert_no_triton_compile(*compile_kernels):
        check(length_sets[1])


@pytest.mark.skipif(not is_cdna5(), reason="the split decode top-k is gfx1250's")
@pytest.mark.parametrize("distribution", ("spread", "integers", "ulp_ties"))
@pytest.mark.parametrize("compute_units", (1, 4, 9))
def test_gfx1250_split_decode_topk_programs_take_tiles_in_turn(
    monkeypatch: pytest.MonkeyPatch, compute_units: int, distribution: str
) -> None:
    # Six rows over 1, 4, or 9 compute units get 1, 2, or 3 programs each for up
    # to 8 tiles, so programs stride over several tiles, unevenly, and short
    # rows leave some programs without a tile.
    monkeypatch.setattr(
        dsa_topk_backend, "_device_compute_units", lambda _: compute_units
    )
    page_size = 64
    topk = 2048
    max_pages = 512
    cols = max_pages * page_size
    lengths = (32768, 24581, 16383, 8197, 4099, 2050)
    rows = len(lengths)
    gen = _generator("cuda", cols + compute_units + len(distribution))
    logits = _multi_cta_topk_logits(distribution, rows, cols, gen)
    for row, row_len in enumerate(lengths):
        # Padding that a selection must never reach.
        logits[row, row_len:] = float("inf")
    block_table = torch.stack(
        [torch.randperm(max_pages, device="cuda", generator=gen) for _ in lengths]
    ).to(torch.int32)
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    out = torch.empty((rows, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
    dsa_topk_backend._dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=page_size,
        topk=topk,
        q_len_per_req=1,
        out=out,
        lens_out=lens_out,
    )
    _check_decode_topk_selection(
        logits,
        lengths,
        out,
        lens_out,
        torch.argsort(block_table.long(), dim=1),
        1,
        page_size,
        topk,
    )


def _multi_cta_topk_logits(
    distribution: str, rows: int, cols: int, gen: torch.Generator
) -> torch.Tensor:
    if distribution == "integers":
        # Exact ties everywhere, so many keys equal the k-th value.
        return torch.randint(0, 64, (rows, cols), device="cuda", generator=gen).float()
    if distribution == "ulp_ties":
        # Keys one ulp apart: the k-th shares a 24-bit prefix; low bits order them.
        logits = -3.0 - torch.rand((rows, cols), device="cuda", generator=gen)
        tied = (
            torch.randint(0, 200, (rows, 3000), device="cuda", generator=gen).int()
            + 0x3F800001
        ).view(torch.float32)
        columns = torch.randint(0, cols, (rows, 3000), device="cuda", generator=gen)
        return logits.scatter_(1, columns, tied)
    scale, shift = _DECODE_TOPK_DISTRIBUTIONS[distribution]
    return (
        torch.randn((rows, cols), device="cuda", generator=gen, dtype=torch.float32)
        * scale
        + shift
    )


def _check_decode_topk_selection(
    logits: torch.Tensor,
    row_lens: Sequence[int],
    out: torch.Tensor,
    lens_out: torch.Tensor,
    logical_page: torch.Tensor,
    q_len_per_req: int,
    page_size: int,
    topk: int,
) -> list[torch.Tensor]:
    torch.testing.assert_close(
        lens_out.cpu(),
        torch.tensor([min(n, topk) for n in row_lens], dtype=torch.int32),
    )
    selections = []
    for row, row_len in enumerate(row_lens):
        req = row // q_len_per_req
        slots = out[row, : min(row_len, topk)].long()
        logical = logical_page[req, slots // page_size] * page_size + slots % page_size
        assert torch.unique(logical).numel() == logical.numel()
        assert (logical < row_len).all()
        torch.testing.assert_close(
            torch.sort(logits[row, logical], descending=True).values,
            torch.topk(logits[row, :row_len], min(row_len, topk)).values,
            rtol=0.0,
            atol=0.0,
        )
        if row_len < topk:
            assert (out[row, row_len:] == -1).all()
        selections.append(torch.sort(logical).values)
    return selections


def _multi_cta_case(rows: int, cols: int, distribution: str):
    return pytest.param(rows, cols, distribution, id=f"{rows}-{cols}-{distribution}")


@pytest.mark.skipif(not is_cdna4(), reason="the multi-CTA decode top-k is gfx950's")
@pytest.mark.parametrize(
    ("rows", "cols", "distribution"),
    (
        # Narrow tiles under 8 rows (one and four rows a request), wide from 8.
        _multi_cta_case(1, 65536, "spread"),
        _multi_cta_case(1, 65536, "ulp_ties"),
        _multi_cta_case(4, 65536, "crowded"),
        _multi_cta_case(4, 65536, "integers"),
        _multi_cta_case(8, 65536, "one_prefix"),
        _multi_cta_case(16, 65536, "integers"),
        _multi_cta_case(32, 65536, "ulp_ties"),
        # Top-2048 MTP verify batches past 32 rows.
        _multi_cta_case(48, 131072, "spread"),
        _multi_cta_case(72, 65536, "crowded"),
        # Past the gathered columns, the rest of a row streams from overflow.
        _multi_cta_case(4, 131072, "one_prefix"),
        _multi_cta_case(4, 131072, "ulp_ties"),
        # Logits as wide as a 256K or 1M max-model-len, mostly over short rows.
        _multi_cta_case(32, 262144, "crowded"),
        _multi_cta_case(32, 262144, "integers"),
        _multi_cta_case(8, 1048576, "integers"),
        _multi_cta_case(8, 1048576, "ulp_ties"),
    ),
)
def test_dsa_decode_topk_multi_cta_selects_the_one_block_set(
    rows: int, cols: int, distribution: str
) -> None:
    # Multi-CTA rows match the one-block kernel's columns unless the k-th value is tied.
    page_size = 64
    topk = 2048
    q_len_per_req = 4 if rows % 4 == 0 else 1
    reqs = rows // q_len_per_req
    max_pages = cols // page_size
    gen = _generator("cuda", rows * 7 + cols + len(distribution))
    plan = dsa_topk_backend._dsa_topk_plan(
        rows, cols, topk, torch.device("cuda"), is_decode=True
    )
    assert plan.kind == (
        "multi-cta-sampled"
        if rows >= dsa_topk_backend._SAMPLED_MULTI_CTA_MIN_ROWS
        else "multi-cta"
    )
    # Full rows, rows past 65536 columns, crowded tails, and rows at or under topk.
    lengths = (cols, 50004, cols - 3, 32765, 8191, 4099, 2050, 2049)[:reqs]
    if reqs > len(lengths):
        lengths += tuple(
            int(n)
            for n in torch.randint(
                topk // 2, cols, (reqs - len(lengths),), generator=torch.Generator()
            )
        )
    row_lens = [
        seq_len - (q_len_per_req - 1) + offset
        for seq_len in lengths
        for offset in range(q_len_per_req)
    ]
    logits = _multi_cta_topk_logits(distribution, rows, cols, gen)
    for row, row_len in enumerate(row_lens):
        # Padding that a selection must never reach.
        logits[row, row_len:] = float("inf")
    block_table = torch.stack(
        [torch.randperm(max_pages, device="cuda", generator=gen) for _ in range(reqs)]
    ).to(torch.int32)
    logical_page = torch.argsort(block_table.long(), dim=1)
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    out = torch.full((rows, topk), -7, device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
    dsa_topk_backend._dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
    )
    selections = _check_decode_topk_selection(
        logits, row_lens, out, lens_out, logical_page, q_len_per_req, page_size, topk
    )

    oneblock_out = torch.full_like(out, -7)
    oneblock_lens = torch.empty_like(lens_out)
    dsa_topk_backend._dsa_oneblock_topk_indices(
        logits,
        block_table,
        seq_lens,
        seq_lens,
        block_table_cols=max_pages,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        is_decode=True,
        emit_positions=False,
        plan=dsa_topk_backend._oneblock_launch_plan(cols, is_decode=True),
        out=oneblock_out,
        lens_out=oneblock_lens,
        compile_only=False,
    )
    oneblock_selections = _check_decode_topk_selection(
        logits,
        row_lens,
        oneblock_out,
        oneblock_lens,
        logical_page,
        q_len_per_req,
        page_size,
        topk,
    )
    for row, row_len in enumerate(row_lens):
        if row_len <= topk:
            continue
        kth = torch.topk(logits[row, :row_len], topk).values[-1]
        if int((logits[row, :row_len] == kth).sum()) == 1:
            torch.testing.assert_close(selections[row], oneblock_selections[row])


@pytest.mark.skipif(not is_cdna4(), reason="the multi-CTA decode top-k is gfx950's")
def test_dsa_decode_topk_multi_cta_selects_the_exact_set_of_verify_rows() -> None:
    # 8 verify rows of 131072 keys in 1M-wide logits: 17 to 64 tiles a row, each
    # listing at most 64 threshold-prefix keys, so the last CTA loads them at once.
    page_size = 64
    topk = 2048
    rows = q_len_per_req = 8
    cols = 1 << 20
    max_pages = cols // page_size
    seq_len = 131072
    gen = _generator("cuda", seq_len + rows)
    # Distinct normal quantiles, so each row's top-k set is unique.
    order = torch.stack(
        [torch.randperm(cols, device="cuda", generator=gen) for _ in range(rows)]
    )
    logits = torch.special.ndtri((order.double() + 0.5) / cols).float()
    row_lens = [seq_len - (q_len_per_req - 1) + offset for offset in range(rows)]
    for row, row_len in enumerate(row_lens):
        logits[row, row_len:] = float("inf")
    block_table = torch.randperm(max_pages, device="cuda", generator=gen).int()[None]
    seq_lens = torch.tensor([seq_len], device="cuda", dtype=torch.int32)
    out = torch.full((rows, topk), -7, device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
    plan = dsa_topk_backend._dsa_topk_plan(
        rows, cols, topk, torch.device("cuda"), is_decode=True
    )
    assert plan.kind == "multi-cta"
    dsa_topk_backend._dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
    )
    selections = _check_decode_topk_selection(
        logits,
        row_lens,
        out,
        lens_out,
        torch.argsort(block_table.long(), dim=1),
        q_len_per_req,
        page_size,
        topk,
    )
    for row, row_len in enumerate(row_lens):
        expected = torch.topk(logits[row, :row_len], topk).indices
        assert torch.equal(selections[row], torch.sort(expected).values)


@pytest.mark.skipif(not is_cdna4(), reason="the multi-CTA decode top-k is gfx950's")
def test_dsa_decode_topk_multi_cta_reuses_its_kernels_across_batches() -> None:
    # Rows and lengths are runtime values; the workspace re-zeroes after every call.
    page_size = 64
    topk = 2048
    cols = 65536
    max_pages = cols // page_size
    gen = _generator("cuda", 11)

    def run(rows: int, seq_len: int) -> None:
        reqs = rows // 4
        lengths = [seq_len - 97 * req for req in range(reqs)]
        row_lens = [n - 3 + offset for n in lengths for offset in range(4)]
        logits = _multi_cta_topk_logits("crowded", rows, cols, gen)
        block_table = torch.stack(
            [
                torch.randperm(max_pages, device="cuda", generator=gen)
                for _ in range(reqs)
            ]
        ).to(torch.int32)
        seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        out = torch.empty((rows, topk), device="cuda", dtype=torch.int32)
        lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
        for _ in range(3):
            dsa_topk_backend._dsa_topk_indices(
                logits,
                seq_lens,
                seq_lens,
                block_table=block_table,
                page_size=page_size,
                topk=topk,
                q_len_per_req=4,
                out=out,
                lens_out=lens_out,
            )
            _check_decode_topk_selection(
                logits,
                row_lens,
                out,
                lens_out,
                torch.argsort(block_table.long(), dim=1),
                4,
                page_size,
                topk,
            )

    run(4, 50004)
    run(16, 50004)
    with assert_no_triton_compile(
        dsa_topk_backend._dsa_multi_cta_histogram_kernel,
        dsa_topk_backend._dsa_multi_cta_select_kernel,
        dsa_topk_backend._dsa_sampled_multi_cta_topk_kernel,
    ):
        run(8, 32771)
        run(4, 9000)
        run(32, 61234)
        run(24, 4100)


def _sorted_decode_topk_case(
    reqs: int, q_len_per_req: int, cols: int, seq_len: int, topk: int, seed: int
):
    """Distinct-valued logits, shuffled block tables, and the rows' causal
    lengths; the last request is short enough to select all its candidates."""
    page_size = 64
    rows = reqs * q_len_per_req
    max_pages = cols // page_size
    gen = _generator("cuda", seed)
    # Distinct normal quantiles, so each row's top-k set is unique.
    order = torch.stack(
        [torch.randperm(cols, device="cuda", generator=gen) for _ in range(rows)]
    )
    logits = torch.special.ndtri((order.double() + 0.5) / cols).float()
    lengths = [seq_len - 97 * req for req in range(reqs - 1)] + [topk // 2]
    row_lens = [
        n - (q_len_per_req - 1) + offset
        for n in lengths
        for offset in range(q_len_per_req)
    ]
    block_table = torch.stack(
        [torch.randperm(max_pages, device="cuda", generator=gen) for _ in range(reqs)]
    ).to(torch.int32)
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    return logits, row_lens, block_table, seq_lens


def _assert_sorted_decode_slots(
    logits: torch.Tensor,
    row_lens: list[int],
    block_table: torch.Tensor,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    q_len_per_req: int,
    topk: int,
) -> None:
    page_size = 64
    for row, row_len in enumerate(row_lens):
        count = min(row_len, topk)
        assert int(lens_out[row]) == count
        positions = torch.sort(torch.topk(logits[row, :row_len], count).indices).values
        pages = block_table[row // q_len_per_req].long()[positions // page_size]
        expected = pages * page_size + positions % page_size
        assert torch.equal(out[row, :count].long(), expected), row
        assert (out[row, count:] == -1).all(), row


@pytest.mark.skipif(not is_cdna4(), reason="the sorted decode top-k is gfx950's")
@pytest.mark.parametrize(
    ("reqs", "q_len_per_req", "cols", "seq_len", "topk", "plan_kind"),
    (
        (1, 4, 2048, 2000, 2048, "trivial"),
        (2, 4, 65536, 50004, 2048, "multi-cta"),
        (24, 4, 40960, 33333, 2048, "oneblock"),
        # Past 2^18 positions the ranking takes three bitmap segments.
        (2, 4, 1 << 20, 600000, 2048, "multi-cta"),
        (3, 4, 1 << 20, 600000, 2048, "multi-cta-sampled"),
        (40, 1, 100032, 90000, 512, "persistent-homogeneous"),
    ),
)
def test_dsa_decode_topk_sorted_emits_the_exact_set_in_position_order(
    reqs: int,
    q_len_per_req: int,
    cols: int,
    seq_len: int,
    topk: int,
    plan_kind: str,
) -> None:
    rows = reqs * q_len_per_req
    logits, row_lens, block_table, seq_lens = _sorted_decode_topk_case(
        reqs, q_len_per_req, cols, seq_len, topk, seed=cols + rows
    )
    plan = dsa_topk_backend._dsa_topk_plan(
        rows, cols, topk, torch.device("cuda"), is_decode=True
    )
    assert plan.kind == plan_kind
    out = torch.full((rows, topk), -7, device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
    dsa_topk_backend._dsa_decode_sorted_topk_slots(
        logits,
        seq_lens,
        block_table,
        page_size=64,
        topk=topk,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
    )
    _assert_sorted_decode_slots(
        logits, row_lens, block_table, out, lens_out, q_len_per_req, topk
    )


@pytest.mark.skipif(not is_cdna4(), reason="the sorted decode top-k is gfx950's")
def test_dsa_decode_topk_sorted_reuses_its_kernels_across_batches() -> None:
    # Rows, lengths and table widths are runtime values of the ordering pass.
    def run(reqs: int, cols: int, seq_len: int) -> None:
        logits, row_lens, block_table, seq_lens = _sorted_decode_topk_case(
            reqs, 4, cols, seq_len, 2048, seed=reqs + cols
        )
        out = torch.empty((reqs * 4, 2048), device="cuda", dtype=torch.int32)
        lens_out = torch.empty((reqs * 4,), device="cuda", dtype=torch.int32)
        dsa_topk_backend._dsa_decode_sorted_topk_slots(
            logits,
            seq_lens,
            block_table,
            page_size=64,
            topk=2048,
            q_len_per_req=4,
            out=out,
            lens_out=lens_out,
        )
        _assert_sorted_decode_slots(
            logits, row_lens, block_table, out, lens_out, 4, 2048
        )

    run(2, 65536, 50004)
    run(12, 32768, 20000)
    with assert_no_triton_compile(dsa_topk_backend._dsa_sort_topk_kernel):
        run(3, 98304, 70001)
        run(9, 24576, 9000)
        run(16, 16384, 16000)


def _split_topk_inputs(
    rows: int,
    cols: int,
    distribution: str,
    lengths: Sequence[int],
    q_len_per_req: int,
    gen: torch.Generator,
    page_size: int = 64,
    topk: int = 2048,
):
    max_pages = cols // page_size
    row_lens = [
        seq_len - (q_len_per_req - 1) + offset
        for seq_len in lengths
        for offset in range(q_len_per_req)
    ]
    logits = _multi_cta_topk_logits(distribution, rows, cols, gen)
    for row, row_len in enumerate(row_lens):
        # Padding that a selection must never reach.
        logits[row, row_len:] = float("inf")
    block_table = torch.stack(
        [
            torch.randperm(max_pages, device="cuda", generator=gen)
            for _ in range(len(lengths))
        ]
    ).to(torch.int32)
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    out = torch.full((rows, topk), -7, device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
    return logits, block_table, seq_lens, row_lens, out, lens_out


def _run_split_topk(inputs, q_len_per_req: int, page_size: int = 64) -> None:
    logits, block_table, seq_lens, _, out, lens_out = inputs
    dsa_topk_backend._dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=page_size,
        topk=out.shape[1],
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
    )


def _check_split_topk(inputs, q_len_per_req: int, page_size: int = 64):
    logits, block_table, _, row_lens, out, lens_out = inputs
    return _check_decode_topk_selection(
        logits,
        row_lens,
        out,
        lens_out,
        torch.argsort(block_table.long(), dim=1),
        q_len_per_req,
        page_size,
        out.shape[1],
    )


@pytest.mark.skipif(not is_cdna5(), reason="the split-row decode top-k is gfx1250's")
@pytest.mark.parametrize(
    ("rows", "cols", "distribution"),
    (
        # Threshold buckets in one register chunk ("spread"), over several
        # listed chunks ("integers", "ulp_ties", "shifted"), and past the list
        # ("one_prefix", "crowded").
        _multi_cta_case(1, 65536, "spread"),
        _multi_cta_case(4, 65536, "ulp_ties"),
        _multi_cta_case(8, 65536, "one_prefix"),
        _multi_cta_case(8, 131072, "shifted"),
        _multi_cta_case(16, 65536, "integers"),
        _multi_cta_case(32, 131072, "crowded"),
        # Logits as wide as a 1M max-model-len, mostly over short rows.
        _multi_cta_case(8, 1048576, "ulp_ties"),
    ),
)
def test_dsa_decode_topk_split_rows_select_the_one_cta_set(
    monkeypatch: pytest.MonkeyPatch, rows: int, cols: int, distribution: str
) -> None:
    # Split rows match the one-CTA kernel's columns unless the k-th value is tied.
    topk = 2048
    q_len_per_req = 4 if rows % 4 == 0 else 1
    reqs = rows // q_len_per_req
    assert rows <= dsa_topk_backend._SPLIT_TOPK_MAX_ROWS
    assert cols >= dsa_topk_backend._SPLIT_TOPK_MIN_COLS
    # Full rows, rows past 65536 columns, crowded tails, and rows at or under topk.
    lengths = (cols, 50004, cols - 3, 32765, 8191, 4099, 2050, 2049)[:reqs]
    inputs = _split_topk_inputs(
        rows,
        cols,
        distribution,
        lengths,
        q_len_per_req,
        _generator("cuda", rows * 5 + cols + len(distribution)),
    )
    _run_split_topk(inputs, q_len_per_req)
    selections = _check_split_topk(inputs, q_len_per_req)

    monkeypatch.setattr(dsa_topk_backend, "_SPLIT_TOPK_MAX_ROWS", 0)
    logits, block_table, seq_lens, row_lens, out, lens_out = inputs
    one_cta = (
        logits,
        block_table,
        seq_lens,
        row_lens,
        torch.full_like(out, -7),
        torch.empty_like(lens_out),
    )
    _run_split_topk(one_cta, q_len_per_req)
    one_cta_selections = _check_split_topk(one_cta, q_len_per_req)
    for row, row_len in enumerate(row_lens):
        if row_len <= topk:
            continue
        kth = torch.topk(logits[row, :row_len], topk).values[-1]
        if int((logits[row, :row_len] == kth).sum()) == 1:
            torch.testing.assert_close(selections[row], one_cta_selections[row])


@pytest.mark.skipif(not is_cdna5(), reason="the split-row decode top-k is gfx1250's")
def test_dsa_decode_topk_split_rows_rearm_across_calls_and_graph_replays() -> None:
    # Rows and lengths are runtime values, and each row's last tile re-zeroes its
    # counters, so repeated calls and graph replays reuse one workspace.
    cols = 65536
    gen = _generator("cuda", 13)

    def inputs(rows: int, seq_len: int, distribution: str = "spread"):
        lengths = [seq_len - 97 * req for req in range(rows // 4)]
        return _split_topk_inputs(rows, cols, distribution, lengths, 4, gen)

    # Launches of 8 or more rows and of fewer run different warp counts.
    for first in (inputs(8, 50004), inputs(4, 50004)):
        for _ in range(3):
            _run_split_topk(first, 4)
            _check_split_topk(first, 4)
    with assert_no_triton_compile(
        dsa_topk_backend._dsa_split_topk_histogram_kernel,
        dsa_topk_backend._dsa_split_topk_select_kernel,
    ):
        for rows, seq_len, distribution in (
            (4, 9000, "integers"),
            (32, 61234, "spread"),
            (16, 20000, "one_prefix"),
        ):
            case = inputs(rows, seq_len, distribution)
            _run_split_topk(case, 4)
            _check_split_topk(case, 4)

        replayed = inputs(8, 40000, "ulp_ties")
        _run_split_topk(replayed, 4)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(2):
                _run_split_topk(replayed, 4)
        for _ in range(3):
            replayed[4].fill_(-7)
            graph.replay()
        torch.cuda.synchronize()
        _check_split_topk(replayed, 4)


@pytest.mark.parametrize(("rows", "cols"), ((1, 8192), (4, 16384), (32, 16384)))
def test_dsa_decode_topk_short_logits_select_largest_values(
    rows: int, cols: int
) -> None:
    # Short logits keep the one-block kernel at small batches, rows <= topk included.
    page_size = 64
    topk = 2048
    q_len_per_req = 4 if rows % 4 == 0 else 1
    reqs = rows // q_len_per_req
    max_pages = cols // page_size
    gen = _generator("cuda", rows * 13 + cols)
    lengths = [cols - 61 * req for req in range(reqs)]
    lengths[-1] = min(lengths[-1], 1500 + q_len_per_req)
    row_lens = [
        seq_len - (q_len_per_req - 1) + offset
        for seq_len in lengths
        for offset in range(q_len_per_req)
    ]
    logits = _multi_cta_topk_logits("crowded", rows, cols, gen)
    for row, row_len in enumerate(row_lens):
        logits[row, row_len:] = float("inf")
    block_table = torch.stack(
        [torch.randperm(max_pages, device="cuda", generator=gen) for _ in range(reqs)]
    ).to(torch.int32)
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    out = torch.full((rows, topk), -7, device="cuda", dtype=torch.int32)
    lens_out = torch.empty((rows,), device="cuda", dtype=torch.int32)
    dsa_topk_backend._dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
    )
    _check_decode_topk_selection(
        logits,
        row_lens,
        out,
        lens_out,
        torch.argsort(block_table.long(), dim=1),
        q_len_per_req,
        page_size,
        topk,
    )


@pytest.mark.skipif(not is_cdna4(), reason="the multi-CTA decode top-k is gfx950's")
def test_dsa_topk_plan_spreads_only_small_decode_batches() -> None:
    device = torch.device("cuda")
    plan = dsa_topk_backend._dsa_topk_plan
    assert plan(4, 65536, 2048, device, is_decode=True).kind == "multi-cta"
    # From 12 rows (measured faster there) the split takes one sampled kernel.
    threshold = dsa_topk_backend._SAMPLED_MULTI_CTA_MIN_ROWS
    assert threshold == 12
    assert plan(threshold - 1, 1 << 20, 2048, device, is_decode=True).kind == (
        "multi-cta"
    )
    assert plan(threshold, 1 << 20, 2048, device, is_decode=True).kind == (
        "multi-cta-sampled"
    )
    assert plan(32, 65536, 2048, device, is_decode=True).kind == "multi-cta-sampled"
    assert (
        plan(4, 65536, 2048, device, is_decode=True).block_n
        < plan(16, 65536, 2048, device, is_decode=True).block_n
    )
    # One 8-row verify request takes the wide tiles too.
    assert (
        plan(8, 1 << 20, 2048, device, is_decode=True).block_n
        == plan(16, 1 << 20, 2048, device, is_decode=True).block_n
    )
    # Top-2048 MTP verify batches up to 72 rows spread too; other widths stop
    # at 32 rows.
    assert plan(72, 65536, 2048, device, is_decode=True).kind == "multi-cta-sampled"
    assert plan(73, 65536, 2048, device, is_decode=True).kind == "oneblock"
    assert plan(33, 65536, 512, device, is_decode=True).kind == "oneblock"
    assert plan(4, 65536, 2048, device, is_decode=False).kind not in (
        "multi-cta",
        "multi-cta-sampled",
    )
    assert plan(4, 2048, 2048, device, is_decode=True).kind == "trivial"
    # Short decode logits: the one-block kernel is faster on every row length.
    assert plan(4, 16384, 2048, device, is_decode=True).kind == "oneblock"
    assert plan(32, 8192, 2048, device, is_decode=True).kind == "oneblock"
    assert plan(4, 16384 + 64, 2048, device, is_decode=True).kind == "multi-cta"
    # Larger decode batches keep the one-block kernel at any max-model-len.
    for rows in (96, 128):
        assert plan(rows, 1 << 20, 2048, device, is_decode=True).kind == "oneblock"
    assert plan(4, 1 << 20, 2048, device, is_decode=True).kind == "multi-cta"


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()),
    reason="requires the AMD Gluon logical top-k",
)
def test_gluon_logical_topk_indices_respects_ragged_ranges_and_outputs() -> None:
    cols = 1024
    topk = 512
    ascending = torch.arange(cols, device="cuda", dtype=torch.float32)
    logits = torch.stack((ascending, -ascending, ascending)).contiguous()
    row_starts = torch.tensor([0, 123, 400], device="cuda", dtype=torch.int32)
    row_ends = torch.tensor([cols, 900, 410], device="cuda", dtype=torch.int32)
    out = torch.empty((3, topk), device="cuda", dtype=torch.int32)
    lens_out = torch.empty((3,), device="cuda", dtype=torch.int32)

    actual_out, actual_lens = gluon_logical_topk_indices(
        logits,
        row_starts,
        row_ends,
        topk=topk,
        out=out,
        lens_out=lens_out,
    )

    assert actual_out is out
    assert actual_lens is lens_out
    expected = torch.full_like(out, -1)
    expected[0] = torch.arange(512, 1024, device="cuda", dtype=torch.int32)
    expected[1] = torch.arange(123, 635, device="cuda", dtype=torch.int32)
    expected[2, :10] = torch.arange(400, 410, device="cuda", dtype=torch.int32)
    expected_lens = torch.tensor([512, 512, 10], device="cuda", dtype=torch.int32)
    candidates = [
        (
            torch.arange(int(start), int(end), device="cuda", dtype=torch.long),
            logits[row, int(start) : int(end)],
        )
        for row, (start, end) in enumerate(zip(row_starts, row_ends, strict=True))
    ]
    _assert_topk_matches(
        actual_out,
        actual_lens,
        expected,
        expected_lens,
        candidates,
    )


def test_dsa_decode_topk_gluon_long_row_uses_radix_path() -> None:
    device = "cuda"
    page_size = 64
    seq_len = 65536
    topk = 2048
    head_dim = 128
    q = torch.ones((1, 1, head_dim), device=device, dtype=torch.bfloat16)
    weights = torch.ones((1, 1), device=device, dtype=torch.float32)
    index_k = torch.zeros((seq_len, head_dim), device=device, dtype=torch.bfloat16)
    index_k[:topk].fill_(1.0)
    packed_index_k, _ = _pack_index_k_cache(index_k, page_size)
    seq_lens = torch.tensor([seq_len], device=device, dtype=torch.int32)
    block_table = torch.arange(
        seq_len // page_size, device=device, dtype=torch.int32
    ).reshape(1, -1)

    topk_slots, topk_lens = gluon_dsa_decode_topk_fp8(
        q,
        weights,
        seq_lens,
        block_table,
        page_size=page_size,
        topk=topk,
        softmax_scale=head_dim**-0.5,
        index_k_cache=packed_index_k,
    )

    expected = torch.arange(topk, device=device, dtype=torch.int32)
    torch.testing.assert_close(topk_lens.cpu(), torch.tensor([topk], dtype=torch.int32))
    torch.testing.assert_close(torch.sort(topk_slots[0]).values.cpu(), expected.cpu())


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 codegen")
@pytest.mark.parametrize("is_decode", [False, True])
def test_dsa_persistent_topk_atomics_reach_l2_before_arrival(is_decode) -> None:
    """Every wave's histogram atomics reach L2 before the program arrives.

    All waves add to the row histogram, then one thread bumps the arrival
    counter, and the last program releases pass_done to the others. Compile
    without launching and check that, on every path, each wave runs
    s_waitcnt vmcnt(0) before the barrier preceding each pass's arrival and
    release.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from utils import vmcnt_zero_before_barrier

    fn = dsa_topk_backend._dsa_persistent_radix_topk_kernel
    pointers = (
        "logits",
        "histograms",
        "pass_arrivals",
        "pass_done",
        "reset_arrivals",
        "output_counters",
        "block_table",
        "row_starts",
        "row_ends",
        "out",
        "lens_out",
    )
    signature = {name: "*i32" for name in pointers}
    signature.update(
        logits="*fp32",
        logits_stride="i32",
        block_table_cols="i32",
        groups_per_row="i32",
    )
    constexprs = {
        "out_stride": 2048,
        "page_size": 64,
        "q_len_per_req": 1,
        "IS_DECODE": is_decode,
        "EMIT_POSITIONS": False,
        "TOPK": 2048,
        "BLOCK_N": 8192,
    }
    signature.update({name: "constexpr" for name in constexprs})
    signature = {name: signature[name] for name in fn.arg_names}
    attrs = {
        (index,): [["tt.divisibility", 16]]
        for index, name in enumerate(fn.arg_names)
        if name in pointers
    }
    kernel = triton.compile(
        gluon._runtime.GluonASTSource(
            fn, signature, constexprs=constexprs, attrs=attrs
        ),
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={
            "num_warps": dsa_topk_backend._PERSISTENT_NUM_WARPS,
            **extern_compile_options(),
        },
    )
    # Each pass has one arrival and one pass_done atomic on a scalar address,
    # and the passes come first in program order; the later output-slot and
    # reset atomics publish no histogram.
    passes = int(dsa_topk_backend._PERSISTENT_NUM_PASSES)
    atomics = vmcnt_zero_before_barrier(
        kernel.asm["amdgcn"],
        "_dsa_persistent_radix_topk_kernel",
        r"\bglobal_atomic_add v\d+, v\d+, (?:v\d+, )?s\[",
    )[: 2 * passes]
    assert len(atomics) == 2 * passes, atomics
    assert all(waited for _, waited, _ in atomics), atomics


def test_dsa_prefill_topk_gluon_long_row_uses_radix_path() -> None:
    device = "cuda"
    page_size = 64
    seq_len = 65536
    topk = 2048
    head_dim = 128
    q = torch.ones((1, 1, head_dim), device=device, dtype=torch.bfloat16)
    weights = torch.ones((1, 1), device=device, dtype=torch.float32)
    index_k = torch.zeros((seq_len, head_dim), device=device, dtype=torch.bfloat16)
    index_k[:topk].fill_(1.0)
    packed_index_k, _ = _pack_index_k_cache(index_k, page_size)
    kv_workspace_slots = torch.arange(seq_len, device=device, dtype=torch.int64)
    row_starts = torch.tensor([0], device=device, dtype=torch.int32)
    row_ends = torch.tensor([seq_len], device=device, dtype=torch.int32)

    workspace_indices, topk_lens = gluon_dsa_prefill_topk_fp8(
        q,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        topk=topk,
        softmax_scale=head_dim**-0.5,
        index_k_cache=packed_index_k,
        page_size=page_size,
    )

    expected = torch.arange(topk, device=device, dtype=torch.int32)
    torch.testing.assert_close(topk_lens.cpu(), torch.tensor([topk], dtype=torch.int32))
    torch.testing.assert_close(
        torch.sort(workspace_indices[0]).values.cpu(),
        expected.cpu(),
    )


def _dsa_visible_ranges(case: _DSACase, device: str) -> tuple[list[range], int]:
    if case.mode == "decode":
        assert case.visible_lens is not None
        ranges = [range(0, int(visible_len)) for visible_len in case.visible_lens]
        return ranges, _round_up_to_page(max(case.visible_lens), 64)

    assert case.prefix_lens is not None
    assert case.extend_lens is not None
    kv_workspace_slots, _, _, ranges = _make_prefill_workspace(
        case.prefix_lens,
        case.extend_lens,
        device=device,
    )
    return ranges, _round_up_to_page(int(kv_workspace_slots.numel()), 64)


def _make_selected_topk_slots(
    case: _DSACase,
    visible_ranges: Sequence[range],
    *,
    device: str,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert case.topk_lens is not None
    assert len(case.topk_lens) == len(visible_ranges)
    topk_slots = torch.full(
        (len(visible_ranges), case.topk), -1, device=device, dtype=torch.int32
    )
    lens: list[int] = []
    for token, visible_range in enumerate(visible_ranges):
        visible_count = len(visible_range)
        count = min(int(case.topk_lens[token]), visible_count, int(case.topk))
        lens.append(count)
        if count == 0:
            continue
        candidates = torch.arange(
            visible_range.start,
            visible_range.stop,
            device=device,
            dtype=torch.int32,
        )
        perm = torch.randperm(visible_count, device=device, generator=generator)[:count]
        topk_slots[token, :count] = candidates.index_select(0, perm)
    return topk_slots, torch.tensor(lens, device=device, dtype=torch.int32)


def _assert_slots_visible(
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    visible_ranges: Sequence[range],
) -> None:
    for token, visible_range in enumerate(visible_ranges):
        count = int(topk_lens[token].item())
        valid = topk_slots[token, :count]
        if count:
            assert (valid >= visible_range.start).all()
            assert (valid < visible_range.stop).all()
        assert (topk_slots[token, count:] == -1).all()


# Decode and prefill share the packed sparse kernel, which converts any query
# dtype on load: a BF16 and an FP8 query.
@pytest.mark.parametrize(
    ("api", "q_dtype"),
    [
        pytest.param(gluon_dsa_decode, torch.bfloat16, id="q_bf16-decode"),
        pytest.param(gluon_dsa_prefill, torch.float8_e4m3fn, id="q_e4m3-prefill"),
    ],
)
def test_dsa_with_sparse_kvcache(api, q_dtype: torch.dtype) -> None:
    device = "cuda"
    tokens = 3
    num_heads = 2
    num_slots = 16
    topk = 512
    kv_lora_rank = 128
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    q_bf16 = torch.randn(
        tokens,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    q = q_bf16.to(q_dtype)
    latent = torch.randn(num_slots, kv_lora_rank, device=device, dtype=torch.bfloat16)
    rope = torch.randn(num_slots, qk_rope_head_dim, device=device, dtype=torch.bfloat16)
    sparse_kv, dequant_latent = dsa_pack_fp8_sparse_kv(latent, rope)
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    topk_lens = torch.tensor([5, 7, 4], device=device, dtype=torch.int32)
    for token in range(tokens):
        count = int(topk_lens[token].item())
        topk_slots[token, :count] = torch.randperm(num_slots, device=device)[:count]

    out = api(
        q=q,
        kv_cache=None,
        sparse_kv_cache=sparse_kv,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=64,
    )

    ref = torch_dsa_sparse_attention(
        q,
        dequant_latent,
        rope,
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    assert out.shape == (tokens, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


_DSA_DTYPES = {
    "bf16": torch.bfloat16,
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
}


def _dense_kvcache_case(kv_lora_rank: int, q_name: str, kv_name: str, mode: str):
    dtypes = q_name if q_name == kv_name else f"{q_name}-q-{kv_name}-kv"
    return pytest.param(
        gluon_dsa_decode if mode == "decode" else gluon_dsa_prefill,
        _DSA_DTYPES[q_name],
        _DSA_DTYPES[kv_name],
        kv_lora_rank,
        id=f"rank_{kv_lora_rank}-{dtypes}-{mode}",
    )


# Rank 128 takes the scalar kernel, which converts any input dtype on load and
# compiles slowly, so it runs BF16, FP8 and one mixed pair. Rank 512 takes the
# tiled kernel; decode and prefill differ there only for same-dtype FP8, where
# prefill has its own kernel. Its mixed pairs convert their inputs: one pair
# per dtype on each side (test_dsa_decode_glm53_flash_graph_tracks_live_lengths
# runs the other three pairs without RoPE).
@pytest.mark.parametrize(
    ("api", "q_dtype", "kv_dtype", "kv_lora_rank"),
    [
        _dense_kvcache_case(128, "bf16", "bf16", "decode"),
        _dense_kvcache_case(128, "bf16", "bf16", "prefill"),
        _dense_kvcache_case(128, "e5m2", "e5m2", "prefill"),
        _dense_kvcache_case(128, "bf16", "e4m3", "decode"),
        _dense_kvcache_case(512, "bf16", "bf16", "decode"),
        _dense_kvcache_case(512, "e4m3", "e4m3", "decode"),
        _dense_kvcache_case(512, "e4m3", "e4m3", "prefill"),
        _dense_kvcache_case(512, "e5m2", "e5m2", "decode"),
        _dense_kvcache_case(512, "e5m2", "e5m2", "prefill"),
        _dense_kvcache_case(512, "bf16", "e4m3", "decode"),
        _dense_kvcache_case(512, "e4m3", "e5m2", "prefill"),
        _dense_kvcache_case(512, "e5m2", "bf16", "decode"),
    ],
)
def test_dsa_dense_kvcache(
    api,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
) -> None:
    device = "cuda"
    tokens = 3
    num_heads = 2
    num_slots = 144
    topk = 512
    qk_rope_head_dim = 64
    qk_nope_head_dim = 192 if kv_lora_rank == 512 else 128
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    q_bf16 = torch.randn(
        tokens,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    q = q_bf16.to(q_dtype)
    latent = torch.randn(num_slots, kv_lora_rank, device=device, dtype=torch.bfloat16)
    rope = torch.randn(num_slots, qk_rope_head_dim, device=device, dtype=torch.bfloat16)
    kv_cache = torch.cat([latent, rope], dim=-1).to(kv_dtype)
    dequant_latent = kv_cache[:, :kv_lora_rank].float().to(torch.bfloat16)
    dequant_rope = kv_cache[:, kv_lora_rank:].float().to(torch.bfloat16)
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    topk_lens = torch.tensor([5, 65, 129], device=device, dtype=torch.int32)
    for token in range(tokens):
        count = int(topk_lens[token].item())
        topk_slots[token, :count] = torch.randperm(num_slots, device=device)[:count]

    out = api(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=64,
    )

    ref = torch_dsa_sparse_attention(
        q,
        dequant_latent,
        dequant_rope,
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    assert out.shape == (tokens, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


_GLM52_PRODUCTION_LENGTHS = {
    "static-full-width": ((0, 1, 31, 32, 33, 63, 64, 65, 2048), 2112),
    "dynamic-short-list": ((0, 1, 31, 32, 33, 63, 64, 65), 65),
    "single-row-full-width": ((2048,), 2112),
    "multi-row-full-width": ((2048, 2048), 2112),
    "registered-width-1024": ((1024,), 1024),
    "dynamic-split-rows": ((0, 1, 31, 32, 33, 65, 1025), 1025),
}


def _glm52_production_case(fp8_name: str, lengths: str, mode: str):
    return pytest.param(
        gluon_dsa_decode if mode == "decode" else gluon_dsa_prefill,
        *_GLM52_PRODUCTION_LENGTHS[lengths],
        _DSA_DTYPES[fp8_name],
        id=f"{fp8_name}-{lengths}-{mode}",
    )


# Each FP8 kernel (decode and prefill, E4M3 and E5M2) over two length sets;
# every length set, and so every split count, runs at least once.
@pytest.mark.parametrize(
    ("api", "valid_lengths", "max_seqlen_k", "fp8_dtype"),
    [
        _glm52_production_case("e4m3", "static-full-width", "decode"),
        _glm52_production_case("e4m3", "single-row-full-width", "decode"),
        _glm52_production_case("e5m2", "dynamic-short-list", "decode"),
        _glm52_production_case("e5m2", "registered-width-1024", "decode"),
        _glm52_production_case("e4m3", "dynamic-short-list", "prefill"),
        _glm52_production_case("e4m3", "dynamic-split-rows", "prefill"),
        _glm52_production_case("e5m2", "static-full-width", "prefill"),
        _glm52_production_case("e5m2", "multi-row-full-width", "prefill"),
    ],
)
def test_dsa_dense_fp8_glm52_production_shape(
    api,
    valid_lengths: tuple[int, ...],
    max_seqlen_k: int,
    fp8_dtype: torch.dtype,
) -> None:
    device = "cuda"
    tokens = len(valid_lengths)
    num_heads = 16
    num_slots = 2112
    topk = 2048
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    qk_nope_head_dim = 192
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    gen = _generator(device, 401)

    q = _randn_bf16(
        (tokens, num_heads, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=gen,
    ).to(fp8_dtype)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=gen,
    ).to(fp8_dtype)
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    topk_lens = torch.tensor(valid_lengths, device=device, dtype=torch.int32)
    for token, count in enumerate(topk_lens.tolist()):
        topk_slots[token, :count] = torch.randperm(
            max_seqlen_k, device=device, generator=gen, dtype=torch.int32
        )[:count]

    out = api(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=max_seqlen_k,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=64,
        q_len_per_req=4 if api is gluon_dsa_decode else 1,
    )

    ref = torch_dsa_sparse_attention(
        q,
        kv_cache[:, :kv_lora_rank],
        kv_cache[:, kv_lora_rank:],
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    assert out.shape == (tokens, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    empty_rows = torch.tensor(
        [row for row, valid_len in enumerate(valid_lengths) if valid_len == 0],
        device=device,
        dtype=torch.int64,
    )
    empty_out = out.index_select(0, empty_rows)
    torch.testing.assert_close(
        empty_out, torch.zeros_like(empty_out), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


@pytest.mark.parametrize(
    "api",
    [
        pytest.param(gluon_dsa_decode, id="decode"),
        pytest.param(gluon_dsa_prefill, id="prefill"),
    ],
)
def test_dsa_dense_fp8_ignores_poisoned_unselected_rows(api) -> None:
    device = "cuda"
    valid_lengths = (0, 1, 65, 1000, 2048)
    tokens = len(valid_lengths)
    num_heads = 8
    num_slots = 4160
    topk = 2048
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    qk_nope_head_dim = 192
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    gen = _generator(device, 409)

    q = _randn_bf16(
        (tokens, num_heads, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=gen,
    ).to(torch.float8_e4m3fn)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=gen,
    )
    poisoned = torch.arange(0, num_slots, 7, device=device, dtype=torch.int32)
    kv_cache[poisoned.long()] = float("nan")
    kv_cache = kv_cache.to(torch.float8_e4m3fn)
    is_clean = torch.ones(num_slots, device=device, dtype=torch.bool)
    is_clean[poisoned.long()] = False
    clean = torch.nonzero(is_clean).flatten().to(torch.int32)

    topk_slots = poisoned[torch.arange(topk, device=device) % poisoned.numel()]
    topk_slots = topk_slots.repeat(tokens, 1).contiguous()
    topk_lens = torch.tensor(valid_lengths, device=device, dtype=torch.int32)
    for token, count in enumerate(valid_lengths):
        perm = torch.randperm(clean.numel(), device=device, generator=gen)[:count]
        topk_slots[token, :count] = clean[perm]
    topk_slots[3, 100:900:9] = -1

    out = api(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=64,
        q_len_per_req=1,
    )

    ref = torch_dsa_sparse_attention(
        q,
        kv_cache[:, :kv_lora_rank],
        kv_cache[:, kv_lora_rank:],
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0], torch.zeros_like(out[0]), rtol=0.0, atol=0.0)
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 prefill splits for four waves")
@pytest.mark.parametrize(
    ("tokens", "expected_splits"), [(96, 8), (160, 4), (288, 2), (448, 2), (600, 1)]
)
def test_dsa_dense_prefill_splits_keys_for_four_waves(
    tokens, expected_splits, monkeypatch
) -> None:
    # Short prefill chunks split each token's keys for four waves of 16-head
    # workgroups; decode keeps its own split rule.
    device = "cuda"
    num_heads, num_slots, topk = 12, 4160, 2048
    gen = _generator(device, 413)
    q = _randn_bf16((tokens, num_heads, 576), device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    kv_cache = _randn_bf16((num_slots, 576), device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    topk_slots = torch.stack(
        [
            torch.randperm(num_slots, device=device, generator=gen)[:topk]
            for _ in range(tokens)
        ]
    ).to(torch.int32)
    topk_lens = torch.full((tokens,), topk, device=device, dtype=torch.int32)
    kwargs = dict(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=576**-0.5,
        page_size=64,
    )
    select = gfx1250_dsa_backend._select_num_kv_splits
    picked = []

    def record(**options):
        picked.append(select(**options))
        return picked[-1]

    monkeypatch.setattr(gfx1250_dsa_backend, "_select_num_kv_splits", record)
    split = gfx1250_dsa_backend.launch_gluon_dsa_prefill_gfx1250(**kwargs)
    assert picked == [expected_splits]
    monkeypatch.setattr(gfx1250_dsa_backend, "_select_num_kv_splits", lambda **_: 1)
    whole = gfx1250_dsa_backend.launch_gluon_dsa_prefill_gfx1250(**kwargs)
    torch.testing.assert_close(split.float(), whole.float(), rtol=2e-2, atol=2e-2)
    assert _decode_splits_unchanged(select)


def _decode_splits_unchanged(select) -> bool:
    """The decode rule still targets two waves at 512 latent columns."""
    return (
        select(
            num_tokens=160,
            num_heads=12,
            topk_width=2048,
            max_seqlen_k=1 << 20,
            block_h=16,
            block_k=64,
            kv_lora_rank=512,
        )
        == 2
    )


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 dense prefill stores into out")
@pytest.mark.parametrize("tokens", [5, 600], ids=["split", "unsplit"])
def test_dsa_dense_prefill_stores_into_the_callers_out(tokens) -> None:
    # A caller's contiguous out takes the dense prefill's stores directly,
    # through the split-K reduction or the unsplit kernel, bit for bit what
    # the launch returns without one.
    device = "cuda"
    num_heads = 12
    num_slots = 4160
    topk = 2048
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    gen = _generator(device, 411)
    q = _randn_bf16(
        (tokens, num_heads, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=gen,
    ).to(torch.float8_e4m3fn)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank + qk_rope_head_dim), device=device, generator=gen
    ).to(torch.float8_e4m3fn)
    topk_slots = torch.stack(
        [
            torch.randperm(num_slots, device=device, generator=gen)[:topk]
            for _ in range(tokens)
        ]
    ).to(torch.int32)
    topk_lens = torch.randint(
        1, topk + 1, (tokens,), device=device, generator=gen, dtype=torch.int32
    )
    kwargs = dict(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=128,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=0.07,
        page_size=64,
    )
    expected = gluon_dsa_prefill(**kwargs)
    out = torch.full(
        (tokens, num_heads * kv_lora_rank),
        float("nan"),
        device=device,
        dtype=torch.bfloat16,
    )
    actual = gluon_dsa_prefill(**kwargs, out=out)
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out.view_as(expected), expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 unsplit FP8 prefill kernel")
@pytest.mark.parametrize("num_heads", [12, 32])
def test_dsa_dense_prefill_unsplit_fp8_tiles_match_the_decode_kernel(
    num_heads,
) -> None:
    # An unsplit FP8 prefill (1024 tokens) runs the prefill kernel whose
    # softmax stays in the score product's layout and whose probabilities
    # round to FP8 at 2^8 their value: within the order of its row sums and
    # that rounding of the decode kernel's unsplit launch, and as close to
    # the fp32 reference, over rows with no, one, a tile and a bit, or a
    # share of invalid keys, in one and two 16-head blocks.
    device = "cuda"
    tokens, num_slots, topk = 1024, 4160, 2048
    softmax_scale = 576**-0.5
    gen = _generator(device, 417)
    q = _randn_bf16((tokens, num_heads, 576), device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    kv_cache = _randn_bf16((num_slots, 576), device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    topk_slots = torch.stack(
        [
            torch.randperm(num_slots, device=device, generator=gen)[:topk]
            for _ in range(tokens)
        ]
    ).to(torch.int32)
    topk_lens = torch.randint(
        1, topk + 1, (tokens,), device=device, generator=gen, dtype=torch.int32
    )
    topk_lens[:4] = torch.tensor([0, 1, 65, topk], device=device)
    topk_slots[3, 100:900:9] = -1
    kwargs = dict(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=softmax_scale,
        page_size=64,
    )
    got = gluon_dsa_prefill(**kwargs)
    decode = gfx1250_dsa_backend._run_dense(
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        softmax_scale=softmax_scale,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_h=16,
        max_seqlen_k=num_slots,
        split_kv=False,
    )
    ref = torch_dsa_sparse_attention(
        q, kv_cache[:, :512], kv_cache[:, 512:], topk_slots, topk_lens, softmax_scale
    )
    assert torch.equal(got[0], torch.zeros_like(got[0]))
    torch.testing.assert_close(got.float(), decode.float(), rtol=1e-2, atol=1e-2)
    got_error = (got.float() - ref.float()).abs()
    decode_error = (decode.float() - ref.float()).abs()
    assert got_error.max() <= 1.25 * decode_error.max()
    assert got_error.mean() <= 1.05 * decode_error.mean()


def test_dsa_decode_sparse_kvcache_trims_large_topk_for_tiny_lens() -> None:
    device = "cuda"
    tokens = 2
    num_heads = 2
    num_slots = 8
    topk = 2048
    kv_lora_rank = 128
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    q = torch.randn(
        tokens,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
        device=device,
        dtype=torch.bfloat16,
    ).to(torch.float8_e4m3fn)
    latent = torch.randn(num_slots, kv_lora_rank, device=device, dtype=torch.bfloat16)
    rope = torch.randn(num_slots, qk_rope_head_dim, device=device, dtype=torch.bfloat16)
    sparse_kv, dequant_latent = dsa_pack_fp8_sparse_kv(latent, rope)
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    topk_lens = torch.tensor([1, 3], device=device, dtype=torch.int32)
    topk_slots[0, 0] = 2
    topk_slots[1, :3] = torch.tensor([0, 5, 7], device=device, dtype=torch.int32)

    out = gluon_dsa_decode(
        q=q,
        kv_cache=None,
        sparse_kv_cache=sparse_kv,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=64,
    )

    ref = torch_dsa_sparse_attention(
        q,
        dequant_latent,
        rope,
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    assert out.shape == (tokens, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()),
    reason="GLM-5.3-Flash native FP8 decode requires AMD CDNA4 or CDNA5",
)
def test_dsa_decode_glm53_flash_native_fp8_matrix() -> None:
    device = "cuda"
    num_heads = 16
    num_slots = 2051
    topk = 2051
    valid_topk = 2048
    kv_lora_rank = 512
    qk_nope_head_dim = 256
    generator = _generator(device, 1201)

    q = _randn_bf16(
        (1, num_heads, kv_lora_rank), device=device, generator=generator
    ).to(torch.float8_e4m3fn)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank), device=device, generator=generator
    ).to(torch.float8_e4m3fn)
    topk_slots = torch.full((1, topk), -1, device=device, dtype=torch.int32)
    topk_slots[0, :valid_topk] = torch.randperm(
        num_slots, device=device, generator=generator
    )[:valid_topk]
    topk_lens = torch.tensor([valid_topk], device=device, dtype=torch.int32)
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim)

    out = gluon_dsa_decode(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=0,
        softmax_scale=softmax_scale,
        page_size=64,
    )
    selected = kv_cache[topk_slots[0, :valid_topk].long()].float()
    probs = torch.softmax(q[0].float() @ selected.T * softmax_scale, dim=-1)
    ref = probs @ selected

    assert out.shape == (1, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out[0].float(), ref, rtol=8e-2, atol=8e-2)


@pytest.mark.parametrize(
    ("tokens", "topk", "is_prefill", "expected_splits"),
    (
        (1, 1024, False, 4),
        (16, 1024, False, 4),
        (32, 2048, False, 8),
        (64, 2048, False, 4),
        (511, 2048, True, 4),
        (512, 2048, True, 1),
        (512, 2048, False, 4),
        (65488, 2051, True, 1),
    ),
)
def test_dsa_native_fp8_split_schedule(
    tokens: int,
    topk: int,
    is_prefill: bool,
    expected_splits: int,
) -> None:
    assert (
        gfx950_dsa_backend._select_num_kv_splits(
            num_tokens=tokens,
            num_heads=16,
            topk_width=topk,
            max_seqlen_k=topk,
            is_fp8=True,
            native_fp8=True,
            is_prefill=is_prefill,
        )
        == expected_splits
    )


@pytest.mark.parametrize(
    ("tokens", "heads", "topk", "min_splits", "expected"),
    # The most power-of-two splits whose programs fit one a CU (at most a
    # 128-key tile each, at least min_splits), two KV stages while they do.
    (
        (32, 16, 2048, 1, (8, 2)),
        (48, 8, 2048, 1, (4, 2)),
        (64, 16, 2048, 1, (4, 2)),
        (96, 16, 2048, 1, (2, 2)),
        (128, 8, 2048, 1, (2, 2)),
        (256, 16, 2048, 1, (1, 2)),
        (256, 16, 2048, 2, (2, 1)),
        (512, 16, 2048, 1, (1, 1)),
        (32, 64, 2048, 1, (4, 2)),
        (32, 16, 512, 1, (4, 2)),
        (40, 16, 2051, 1, (4, 2)),
    ),
)
def test_dsa_decode_core_schedule(
    tokens: int, heads: int, topk: int, min_splits: int, expected: tuple[int, int]
) -> None:
    plan = gfx950_dsa_backend._decode_core_plan(
        tokens=tokens, heads=heads, topk=topk, min_splits=min_splits
    )
    assert plan == ("decode_fp8", *expected)


@pytest.mark.parametrize(
    (
        "tokens",
        "topk_width",
        "max_seqlen_k",
        "qk_rope_head_dim",
        "expected_splits",
    ),
    (
        (1, 2048, 2047, 0, 1),
        (16, 2048, 2047, 0, 16),
        (32, 2048, 2047, 0, 1),
        (64, 2048, 2047, 0, 4),
        (16, 2051, 131072, 0, 16),
        (64, 2049, 131072, 0, 4),
        (64, 2051, 131072, 0, 4),
        (64, 2051, 1961, 0, 1),
        (64, 2051, 131072, 64, 1),
        (64, 2052, 131072, 0, 1),
    ),
)
def test_dsa_glm53_bf16_split_schedule(
    tokens: int,
    topk_width: int,
    max_seqlen_k: int,
    qk_rope_head_dim: int,
    expected_splits: int,
) -> None:
    assert (
        gfx950_dsa_backend._select_num_kv_splits(
            num_tokens=tokens,
            num_heads=16,
            topk_width=topk_width,
            max_seqlen_k=max_seqlen_k,
            is_fp8=False,
            qk_rope_head_dim=qk_rope_head_dim,
        )
        == expected_splits
    )


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 dense decode head tiling")
@pytest.mark.parametrize(
    (
        "tokens",
        "num_heads",
        "topk_width",
        "max_seqlen_k",
        "block_k",
        "kv_lora_rank",
        "expected_block_h",
    ),
    (
        (64, 8, 2048, 50000, 32, 512, 8),
        (8, 16, 2048, 50000, 32, 512, 8),
        (16, 16, 2048, 50000, 32, 512, 16),
        (64, 16, 2048, 50000, 32, 512, 16),
        (16, 16, 2048, 50000, 64, 512, 16),
        # Short contexts and the rank-128 BF16 cap leave 8 splits per tile.
        (16, 16, 2048, 300, 32, 512, 8),
        (16, 16, 1024, 50000, 32, 128, 8),
        # Past a token per CU, FP8 tiles take 32 heads; BF16 ones keep 16.
        (256, 96, 2048, 217344, 64, 512, 16),
        (288, 96, 2048, 217344, 64, 512, 32),
        (288, 96, 2048, 217344, 32, 512, 16),
    ),
)
def test_dsa_gfx1250_decode_block_h(
    tokens: int,
    num_heads: int,
    topk_width: int,
    max_seqlen_k: int,
    block_k: int,
    kv_lora_rank: int,
    expected_block_h: int,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.attention import (
        _select_decode_block_h,
    )

    assert (
        _select_decode_block_h(
            num_tokens=tokens,
            num_heads=num_heads,
            topk_width=topk_width,
            max_seqlen_k=max_seqlen_k,
            block_k=block_k,
            kv_lora_rank=kv_lora_rank,
        )
        == expected_block_h
    )


# TP8's 12 FP8 heads over up to 16 rows take one 16-head tile with splits for
# a wave of CTAs, up to 32; more rows, BF16 caches and other head counts keep
# the 8/16/32-head rule and its split cap.
@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 dense decode schedule")
@pytest.mark.parametrize(
    ("tokens", "num_heads", "block_k", "expected_block_h", "expected_splits"),
    (
        (1, 12, 64, 16, 32),
        (8, 12, 64, 16, 32),
        (16, 12, 64, 16, 16),
        (32, 12, 64, 8, 8),
        (8, 12, 32, 8, 16),
        (8, 16, 64, 8, 16),
        (288, 96, 64, 32, 1),
    ),
)
def test_dsa_gfx1250_decode_schedule(
    tokens: int,
    num_heads: int,
    block_k: int,
    expected_block_h: int,
    expected_splits: int,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.attention import (
        _select_decode_schedule,
    )

    shape = dict(
        num_tokens=tokens,
        num_heads=num_heads,
        topk_width=2048,
        max_seqlen_k=217344,
        block_k=block_k,
        kv_lora_rank=512,
    )
    schedule = _select_decode_schedule(**shape)
    assert schedule["block_h"] == expected_block_h
    splits = gfx1250_dsa_backend._select_num_kv_splits(
        **shape,
        block_h=schedule["block_h"],
        target_waves=schedule["split_waves"],
        max_splits=schedule["max_splits"],
    )
    assert splits == expected_splits


# K3.1 under KVP8: a rank attends all 96 gathered query heads over the slots it
# owns of a 2048-slot selection and hands the partials combine an output and
# its natural-log LSE. 16 rows split, and the reduce writes both; 48 rows fill
# the GPU unsplit, and the attention kernel writes both itself; 264 rows do so
# in 32-head tiles.
@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 dense decode LSE")
@pytest.mark.parametrize(("tokens", "expected_splits"), ((16, 4), (48, 1), (264, 1)))
def test_dsa_gfx1250_decode_lse_split_and_unsplit(
    tokens: int, expected_splits: int
) -> None:
    device = "cuda"
    heads, topk, pages = 96, 2048, 64
    softmax_scale = 192**-0.5
    generator = _generator(device, 1203 + tokens)
    cache = torch.randn(
        (pages, 64, 1, 576), device=device, dtype=torch.bfloat16, generator=generator
    ).to(torch.float8_e4m3fn)
    q = torch.randn(
        (tokens, heads, 576), device=device, dtype=torch.bfloat16, generator=generator
    ).to(torch.float8_e4m3fn)
    topk_slots = torch.randint(
        0,
        pages * 64,
        (tokens, topk),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    topk_lens = torch.randint(
        0, 320, (tokens,), device=device, dtype=torch.int32, generator=generator
    )
    # An empty row, an all-invalid live row, a full-width row, -1 holes.
    topk_lens[:3] = torch.tensor([0, 5, topk], device=device, dtype=torch.int32)
    topk_slots[1, :5] = -1
    topk_slots[4::7, ::5] = -1
    assert (
        gfx1250_dsa_backend._select_num_kv_splits(
            num_tokens=tokens,
            num_heads=heads,
            topk_width=topk,
            max_seqlen_k=pages * 64,
            block_h=16,
            block_k=64,
            kv_lora_rank=512,
        )
        == expected_splits
    )

    out, lse = gluon_dsa_decode(
        q=q,
        kv_cache=cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=pages * 64,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=softmax_scale,
        page_size=64,
        return_lse=True,
    )

    keys = cache.view(-1, 576).float()
    want_out = torch.zeros((tokens, heads, 512), device=device)
    want_lse = torch.full((tokens, heads), -torch.inf, device=device)
    for row in range(tokens):
        live = topk_slots[row, : int(topk_lens[row])]
        row_keys = keys[live[live >= 0].long()]
        if row_keys.shape[0]:
            scores = q[row].float() @ row_keys.T * softmax_scale
            want_lse[row] = torch.logsumexp(scores, dim=-1)
            want_out[row] = torch.softmax(scores, dim=-1) @ row_keys[:, :512]
    assert out.shape == (tokens, heads, 512) and out.dtype == torch.bfloat16
    error = out.float() - want_out
    assert error.abs().max() < 0.15
    assert error.square().mean().sqrt() <= 0.02 * want_out.square().mean().sqrt()
    # The empty and all-invalid rows are zero output with a -inf LSE.
    assert not out[:2].any()
    torch.testing.assert_close(lse, want_lse, atol=2e-4, rtol=1e-5)


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()),
    reason="GLM-5.3-Flash BF16 decode requires AMD CDNA4 or CDNA5",
)
@pytest.mark.parametrize("tokens", (16, 64))
def test_dsa_decode_glm53_flash_bf16_split_matrix(tokens: int) -> None:
    device = "cuda"
    num_heads = 16
    num_slots = 256
    topk = 2051
    kv_lora_rank = 512
    qk_nope_head_dim = 256
    generator = _generator(device, 1204 + tokens)

    q = _randn_bf16(
        (tokens, num_heads, kv_lora_rank), device=device, generator=generator
    )
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank), device=device, generator=generator
    )
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    topk_lens = torch.tensor(
        [(row * 17) % (num_slots + 1) for row in range(tokens)],
        device=device,
        dtype=torch.int32,
    )
    for row, length in enumerate(topk_lens.tolist()):
        topk_slots[row, :length] = torch.randperm(
            num_slots, device=device, generator=generator
        )[:length]
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim)

    out = gluon_dsa_decode(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=131072,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=0,
        softmax_scale=softmax_scale,
        page_size=64,
        q_len_per_req=4,
    )
    ref = torch_dsa_sparse_attention(
        q,
        kv_cache,
        torch.empty((num_slots, 0), dtype=q.dtype, device=device),
        topk_slots,
        topk_lens,
        softmax_scale,
    )

    assert out.shape == (tokens, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


def _graph_lengths_case(q_name: str, kv_name: str, tokens: int):
    return pytest.param(
        tokens,
        _DSA_DTYPES[q_name],
        _DSA_DTYPES[kv_name],
        id=f"{q_name}-{kv_name}-{tokens}",
    )


# One row runs unsplit and 16 or 64 rows split (BF16 queries take the GLM-5.3
# schedule, FP8 ones the generic or native one). The mixed pairs are the three
# test_dsa_dense_kvcache leaves out: one per dtype on each side.
@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()),
    reason="GLM-5.3-Flash graph replay requires AMD CDNA4 or CDNA5",
)
@pytest.mark.parametrize(
    ("tokens", "q_dtype", "kv_dtype"),
    (
        _graph_lengths_case("bf16", "bf16", 1),
        _graph_lengths_case("bf16", "bf16", 16),
        _graph_lengths_case("e4m3", "e4m3", 64),
        _graph_lengths_case("e5m2", "e5m2", 16),
        _graph_lengths_case("bf16", "e5m2", 64),
        _graph_lengths_case("e5m2", "e4m3", 1),
        _graph_lengths_case("e4m3", "bf16", 16),
    ),
)
def test_dsa_decode_glm53_flash_graph_tracks_live_lengths(
    tokens: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
) -> None:
    device = "cuda"
    num_heads = 16
    num_slots = 2051
    topk = 2051
    kv_lora_rank = 512
    qk_nope_head_dim = 256
    generator = _generator(device, 1220 + tokens)
    q = _randn_bf16(
        (tokens, num_heads, kv_lora_rank), device=device, generator=generator
    ).to(q_dtype)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank), device=device, generator=generator
    ).to(kv_dtype)
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    topk_lens = torch.empty(tokens, device=device, dtype=torch.int32)
    graph_out = torch.empty(
        (tokens, num_heads, kv_lora_rank), device=device, dtype=torch.bfloat16
    )
    eager_out = torch.empty(
        (tokens, num_heads, kv_lora_rank), device=device, dtype=torch.bfloat16
    )
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim)

    def invoke(out: torch.Tensor) -> None:
        gluon_dsa_decode(
            q=q,
            kv_cache=kv_cache,
            sparse_kv_cache=None,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seqlen_k=131072,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=0,
            softmax_scale=softmax_scale,
            page_size=64,
            q_len_per_req=4,
            out=out,
        )

    topk_lens.fill_(13)
    topk_slots[:, :13] = torch.arange(13, device=device, dtype=torch.int32)
    invoke(graph_out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke(graph_out)

    # Revisit a long row after short/empty rows to exercise shared-buffer reuse
    # and online-softmax state under the same captured launch.
    compile_kernels = (
        (
            gfx950_dsa_backend._dsa_dense_mfma_kv_kernel,
            gfx950_dsa_backend._dsa_dense_mfma_reduce_kernel,
        )
        if is_cdna4()
        else ()
    )
    with assert_no_triton_compile(*compile_kernels):
        for visible in (0, 1, 13, 63, 64, 65, 449, 526, 1961, 2048, 2051, 0, 65, 2051):
            topk_slots.fill_(-1)
            topk_lens.fill_(visible)
            selected = torch.arange(visible, device=device, dtype=torch.int32)
            for row in range(tokens):
                topk_slots[row, :visible] = torch.roll(selected, row)
            graph.replay()
            torch.cuda.synchronize()
            replayed = graph_out.clone()
            invoke(eager_out)
            torch.cuda.synchronize()
            torch.testing.assert_close(replayed, eager_out, rtol=0.0, atol=0.0)
            ref = torch_dsa_sparse_attention(
                q,
                kv_cache,
                torch.empty((num_slots, 0), dtype=kv_cache.dtype, device=device),
                topk_slots,
                topk_lens,
                softmax_scale,
            )
            torch.testing.assert_close(
                replayed.float(), ref.float(), rtol=8e-2, atol=8e-2
            )


def _twelve_head_fp8_split_runs():
    """Runs a 12-head native-FP8 decode, as Kimi-K3.1 at TP8 does, at any batch size."""
    device = "cuda"
    num_heads = 12
    num_slots = 4096
    topk = 2048
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    generator = _generator(device, 1300)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)

    def run(
        tokens: int, *, warm_split_variants: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = _randn_bf16(
            (tokens, num_heads, kv_lora_rank + qk_rope_head_dim),
            device=device,
            generator=generator,
        ).to(torch.float8_e4m3fn)
        topk_slots = torch.stack(
            [
                torch.randperm(num_slots, device=device, generator=generator)[:topk]
                for _ in range(tokens)
            ]
        ).to(torch.int32)
        topk_lens = torch.full((tokens,), topk, device=device, dtype=torch.int32)
        out = gluon_dsa_decode(
            q=q,
            kv_cache=kv_cache,
            sparse_kv_cache=None,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seqlen_k=num_slots,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            page_size=64,
            warm_split_variants=warm_split_variants,
        )
        ref = torch_dsa_sparse_attention(
            q,
            kv_cache[:, :kv_lora_rank],
            kv_cache[:, kv_lora_rank:],
            topk_slots,
            topk_lens,
            softmax_scale,
        )
        return out, ref

    # Off the tuned 16-head schedule, each batch size here gets a different
    # split count within each core.
    for batch_sizes in (_TILE32_DECODE_ROWS, _TILE128_DECODE_ROWS):
        split_counts = {
            tokens: gfx950_dsa_backend._decode_plan(
                num_tokens=tokens,
                returns_lse=False,
                num_heads=num_heads,
                topk_width=topk,
                max_seqlen_k=topk,
                is_fp8=True,
                native_fp8=True,
                qk_rope_head_dim=qk_rope_head_dim,
                is_prefill=False,
            ).splits
            for tokens in batch_sizes
        }
        assert len(set(split_counts.values())) == len(split_counts)
        assert min(split_counts.values()) > 1

    return run


# Decode rows the 32-key-tile core takes (below 32) and the 128-key-tile
# decode core takes (from 32, here all with two KV stages).
_TILE32_DECODE_ROWS = (17, 20, 24, 31, 1)
_TILE128_DECODE_ROWS = (32, 48, 96)


@pytest.mark.skipif(
    not is_cdna4(),
    reason="the split dense kernel is specific to gfx950",
)
def test_dsa_dense_split_count_changes_reuse_one_kv_binary() -> None:
    run = _twelve_head_fp8_split_runs()
    run(1)
    run(32)
    # The reduce kernel compiles once per power-of-two split bucket instead.
    with assert_no_triton_compile(
        gfx950_dsa_backend._dsa_dense_mfma_kv_kernel,
        gfx950_dsa_backend._dsa_sparse_decode_fp8_kernel,
    ):
        for tokens in _TILE32_DECODE_ROWS + _TILE128_DECODE_ROWS:
            out, ref = run(tokens)
            torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


@pytest.mark.skipif(
    not is_cdna4(),
    reason="the split dense kernel is specific to gfx950",
)
def test_dsa_dense_split_variants_compile_during_warmup() -> None:
    run = _twelve_head_fp8_split_runs()
    run(max(_TILE128_DECODE_ROWS), warm_split_variants=True)
    with assert_no_triton_compile(
        gfx950_dsa_backend._dsa_dense_mfma_kv_kernel,
        gfx950_dsa_backend._dsa_sparse_decode_fp8_kernel,
        gfx950_dsa_backend._dsa_dense_mfma_reduce_kernel,
    ):
        for tokens in _TILE32_DECODE_ROWS + _TILE128_DECODE_ROWS:
            out, ref = run(tokens)
            torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


def _projected_value_supported(tokens: int, *, gated: bool) -> bool:
    """Whether the projected decode serves ``tokens`` rows of Kimi-K3.1's
    12-head FP8 decode at TP8 over a 2048-slot selection."""
    return dsa_decode_projected_value_supported(
        tokens=tokens,
        heads=12,
        topk=2048,
        q_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        value_head_dim=128,
        q_len_per_req=1,
        gated=gated,
    )


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()),
    reason="the projected DSA decode is gfx950's and gfx1250's",
)
@pytest.mark.parametrize(
    ("tokens", "gated"), ((1, True), (8, True), (31, True), (8, False))
)
def test_dsa_decode_projected_value_matches_decode_then_projection(
    tokens: int, gated: bool
) -> None:
    _check_projected_value(tokens, gated=gated)


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250's projected DSA decode routes")
@pytest.mark.parametrize(
    ("num_kv_splits", "k_major"),
    ((1, True), (2, False), (4, True), (16, False), (32, True)),
)
def test_gfx1250_dsa_decode_projected_value_split_routes_match_decode_then_projection(
    monkeypatch: pytest.MonkeyPatch, num_kv_splits: int, k_major: bool
) -> None:
    # One key split projects after the core's own merge, more in the
    # projecting reduction; a contiguous weight takes the projection's other
    # loads. The decode and the projected decode read the same split count.
    monkeypatch.setattr(
        gfx1250_dsa_backend, "_select_num_kv_splits", lambda **_: num_kv_splits
    )
    _check_projected_value(8, gated=True, k_major=k_major)


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250's projected DSA decode routes")
@pytest.mark.parametrize("tokens", (1, 8))
def test_gfx1250_dsa_decode_projected_value_fills_fp8_groups(tokens: int) -> None:
    _check_projected_value(tokens, gated=True, fp8=True)


def _check_projected_value(
    tokens: int, *, gated: bool, k_major: bool = True, fp8: bool = False
) -> None:
    device = "cuda"
    num_heads = 12
    num_slots = 4096
    topk = 2048
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    value_head_dim = 128
    generator = _generator(device, 1400 + tokens)
    assert _projected_value_supported(tokens, gated=gated)

    q = _randn_bf16(
        (tokens, num_heads, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=generator,
        scale=0.7,
    ).to(torch.float8_e4m3fn)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=generator,
        scale=0.7,
    ).to(torch.float8_e4m3fn)
    topk_lens = torch.tensor(
        [(topk, 1500, 33, 0)[row % 4] for row in range(tokens)],
        device=device,
        dtype=torch.int32,
    )
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    for row, length in enumerate(topk_lens.tolist()):
        topk_slots[row, :length] = torch.randperm(
            num_slots, device=device, generator=generator
        )[:length]
    # The runtime's W_UV is this K-major view of a contiguous [heads, value,
    # rank] weight.
    value_weight = _randn_bf16(
        (num_heads, value_head_dim, kv_lora_rank),
        device=device,
        generator=generator,
        scale=0.05,
    ).transpose(1, 2)
    if not k_major:
        value_weight = value_weight.contiguous()
    gate = (
        _randn_bf16(
            (tokens, num_heads * value_head_dim),
            device=device,
            generator=generator,
            scale=1.0,
        )
        if gated
        else None
    )
    common_kwargs = {
        "q": q,
        "kv_cache": kv_cache,
        "topk_slots": topk_slots,
        "topk_lens": topk_lens,
        "max_seqlen_k": num_slots,
        "qk_nope_head_dim": qk_nope_head_dim,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "softmax_scale": 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim),
        "page_size": 64,
        "slot_order": "selection",
    }

    latent = dsa_decode(sparse_kv_cache=None, **common_kwargs)
    if is_cdna5():
        # gfx1250's projecting reduction repeats this projection's lanes and
        # sums; the facade picks the grouped WMMA projection, which rounds
        # its sums otherwise.
        expected = gfx1250_dsa_backend.launch_gluon_mla_project_value_gfx1250(
            latent, value_weight, gate=gate
        )
    else:
        expected = mla_project_value(latent, value_weight, gate=gate)
    out = torch.full_like(expected, float("nan"))
    fp8_kwargs = {}
    if fp8:
        fp8_kwargs = {
            "fp8_out": torch.empty_like(out, dtype=torch.float8_e4m3fn),
            "fp8_scales_out": torch.empty(
                tokens, out.shape[1] // 128, device=device, dtype=torch.float32
            ),
        }
    dsa_decode_projected_value(
        value_weight=value_weight, gate=gate, out=out, **fp8_kwargs, **common_kwargs
    )

    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    if fp8:
        from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into

        codes = torch.empty_like(fp8_kwargs["fp8_out"])
        scales = torch.empty_like(fp8_kwargs["fp8_scales_out"])
        fp8_group_quantize_into(expected, codes, scales)
        assert torch.equal(
            fp8_kwargs["fp8_out"].view(torch.uint8), codes.view(torch.uint8)
        )
        assert torch.equal(fp8_kwargs["fp8_scales_out"], scales)


@pytest.mark.skipif(not is_cdna4(), reason="the projected DSA decode is gfx950's")
def test_dsa_decode_projected_value_refuses_rows_off_its_split_schedule() -> None:
    # 32 rows take 16 key splits; the projected reduction repeats the 32-split one.
    assert not _projected_value_supported(32, gated=True)


def _reference_lse(
    q: torch.Tensor,
    latent: torch.Tensor,
    rope: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    keys = torch.cat([latent.float(), rope.float()], dim=-1)
    lse = torch.full(q.shape[:2], -float("inf"), device=q.device)
    for token in range(q.shape[0]):
        count = int(topk_lens[token].item())
        if count:
            selected = keys.index_select(0, topk_slots[token, :count].long())
            scores = (q[token].float() @ selected.T) * softmax_scale
            lse[token] = torch.logsumexp(scores, dim=-1)
    return lse


@pytest.mark.skipif(not is_cdna4(), reason="the LSE output is gfx950's")
@pytest.mark.parametrize(
    ("api", "kv_kind", "num_kv_splits"),
    [
        pytest.param(gluon_dsa_decode, "bf16", 1, id="decode-bf16-one_split"),
        pytest.param(gluon_dsa_decode, "bf16", 4, id="decode-bf16-four_splits"),
        pytest.param(gluon_dsa_decode, "e4m3", 1, id="decode-e4m3-one_split"),
        pytest.param(gluon_dsa_decode, "e4m3", 4, id="decode-e4m3-four_splits"),
        pytest.param(gluon_dsa_decode, "sparse", None, id="decode-packed_sparse"),
        pytest.param(gluon_dsa_prefill, "e4m3", 1, id="prefill-e4m3-one_split"),
        pytest.param(gluon_dsa_prefill, "e4m3", 4, id="prefill-e4m3-four_splits"),
        pytest.param(gluon_dsa_prefill, "sparse", None, id="prefill-packed_sparse"),
    ],
)
def test_dsa_lse_matches_the_reference(
    monkeypatch, api, kv_kind: str, num_kv_splits: int | None
) -> None:
    device = "cuda"
    num_heads = 16
    num_slots = 4096
    topk = 2048
    # The tiled dense kernel needs rank 512. The packed sparse kernel unrolls
    # its rank at compile time, and with and without the LSE each rank-512
    # build takes minutes; test_dsa_glm52_selected_attention_cases covers it.
    kv_lora_rank = 128 if kv_kind == "sparse" else 512
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    generator = _generator(device, 2026)
    if num_kv_splits is not None:
        monkeypatch.setattr(
            gfx950_dsa_backend, "_select_num_kv_splits", lambda **_: num_kv_splits
        )
    q = _randn_bf16(
        (4, num_heads, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=generator,
    )
    latent = _randn_bf16((num_slots, kv_lora_rank), device=device, generator=generator)
    rope = _randn_bf16(
        (num_slots, qk_rope_head_dim), device=device, generator=generator
    )
    if kv_kind == "sparse":
        sparse_kv, ref_latent = dsa_pack_fp8_sparse_kv(latent, rope)
        caches = {"kv_cache": None, "sparse_kv_cache": sparse_kv}
        ref_rope = rope
    else:
        dtype = torch.bfloat16 if kv_kind == "bf16" else torch.float8_e4m3fn
        q = q.to(dtype)
        kv_cache = torch.cat([latent, rope], dim=-1).to(dtype)
        caches = {"kv_cache": kv_cache, "sparse_kv_cache": None}
        ref_latent = kv_cache[:, :kv_lora_rank]
        ref_rope = kv_cache[:, kv_lora_rank:]
    # An empty row, a short row, a partial row and a full selection.
    topk_lens = torch.tensor([0, 7, 700, topk], device=device, dtype=torch.int32)
    topk_slots = torch.full((4, topk), -1, device=device, dtype=torch.int32)
    for token in range(4):
        count = int(topk_lens[token].item())
        topk_slots[token, :count] = torch.randperm(
            num_slots, device=device, generator=generator
        )[:count]

    def attend(return_lse: bool):
        return api(
            q=q,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seqlen_k=num_slots,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            page_size=64,
            return_lse=return_lse,
            **caches,
        )

    out, lse = attend(True)
    assert lse.shape == (4, num_heads) and lse.dtype == torch.float32
    assert torch.equal(out, attend(False))
    assert torch.isneginf(lse[0]).all()
    assert (out[0] == 0).all()
    ref_lse = _reference_lse(
        q, ref_latent, ref_rope, topk_slots, topk_lens, softmax_scale
    )
    torch.testing.assert_close(lse[1:], ref_lse[1:], rtol=0, atol=2e-2)


@pytest.mark.skipif(not is_cdna5(), reason="the dense LSE output is gfx1250's")
@pytest.mark.parametrize("num_kv_splits", [1, 4])
def test_dsa_decode_gfx1250_k31_kvp_lse_matches_the_reference(
    monkeypatch: pytest.MonkeyPatch,
    num_kv_splits: int,
) -> None:
    device = "cuda"
    num_tokens = 4
    num_heads = 96
    num_slots = 4096
    topk = 2048
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    generator = _generator(device, 1250 + num_kv_splits)
    monkeypatch.setattr(
        gfx1250_dsa_backend,
        "_select_num_kv_splits",
        lambda **_: num_kv_splits,
    )

    q = _randn_bf16(
        (num_tokens, num_heads, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    topk_lens = torch.tensor([0, 7, 700, topk], device=device, dtype=torch.int32)
    topk_slots = torch.full((num_tokens, topk), -1, device=device, dtype=torch.int32)
    for token, count in enumerate(topk_lens.tolist()):
        topk_slots[token, :count] = torch.randperm(
            num_slots, device=device, generator=generator
        )[:count]

    out, lse = gluon_dsa_decode(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=64,
        return_lse=True,
    )

    assert out.shape == (num_tokens, num_heads, kv_lora_rank)
    assert lse.shape == (num_tokens, num_heads) and lse.dtype == torch.float32
    assert (out[0] == 0).all()
    assert torch.isneginf(lse[0]).all()
    ref_lse = _reference_lse(
        q,
        kv_cache[:, :kv_lora_rank],
        kv_cache[:, kv_lora_rank:],
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    torch.testing.assert_close(lse[1:], ref_lse[1:], rtol=0, atol=2e-2)


@pytest.mark.skipif(not is_cdna5(), reason="the split partials are gfx1250's")
def test_dsa_decode_gfx1250_graphs_share_split_partials() -> None:
    device = "cuda"
    num_heads = 12
    num_slots = 8192
    topk = 2048
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    softmax_scale = 1.0 / math.sqrt(128 + qk_rope_head_dim)
    generator = _generator(device, 1251)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank + qk_rope_head_dim),
        device=device,
        generator=generator,
    ).to(torch.float8_e4m3fn)

    def make_inputs(rows: int):
        q = torch.empty(
            (rows, num_heads, kv_lora_rank + qk_rope_head_dim),
            device=device,
            dtype=torch.float8_e4m3fn,
        )
        topk_slots = torch.empty((rows, topk), device=device, dtype=torch.int32)
        topk_lens = torch.empty((rows,), device=device, dtype=torch.int32)
        out = torch.empty(
            (rows, num_heads, kv_lora_rank), device=device, dtype=torch.bfloat16
        )
        return q, topk_slots, topk_lens, out

    def fill(inputs) -> None:
        q, topk_slots, topk_lens, _ = inputs
        rows = q.shape[0]
        q.copy_(_randn_bf16(q.shape, device=device, generator=generator).to(q.dtype))
        topk_lens.copy_(
            torch.randint(0, topk + 1, (rows,), device=device, generator=generator).to(
                torch.int32
            )
        )
        topk_lens[0] = topk
        topk_slots.fill_(-1)
        for row, count in enumerate(topk_lens.tolist()):
            topk_slots[row, :count] = torch.randperm(
                num_slots, device=device, generator=generator
            )[:count]

    def invoke(inputs) -> None:
        q, topk_slots, topk_lens, out = inputs
        gluon_dsa_decode(
            q=q,
            kv_cache=kv_cache,
            sparse_kv_cache=None,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seqlen_k=131096,
            qk_nope_head_dim=128,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            page_size=64,
            out=out,
        )

    def check(inputs) -> None:
        q, topk_slots, topk_lens, out = inputs
        ref = torch_dsa_sparse_attention(
            q,
            kv_cache[:, :kv_lora_rank],
            kv_cache[:, kv_lora_rank:],
            topk_slots,
            topk_lens,
            softmax_scale,
        )
        torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)

    # A seven-draft verify (eight rows per request) and a five-draft verify
    # with two back-to-back layers, as the runtime captures them.
    eight = make_inputs(8)
    six_a = make_inputs(6)
    six_b = make_inputs(6)
    for inputs in (eight, six_a, six_b):
        fill(inputs)
        invoke(inputs)
    torch.cuda.synchronize()
    q_device = eight[0].device
    workspace = gfx1250_dsa_backend._SPLIT_PARTIALS[q_device]

    graph_eight = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_eight):
        invoke(eight)
    graph_six = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_six):
        invoke(six_a)
        invoke(six_b)
    assert gfx1250_dsa_backend._SPLIT_PARTIALS[q_device] is workspace

    for _ in range(3):
        for inputs in (eight, six_a, six_b):
            fill(inputs)
        graph_eight.replay()
        graph_six.replay()
        torch.cuda.synchronize()
        for inputs in (eight, six_a, six_b):
            check(inputs)


@pytest.mark.skipif(
    not is_cdna4(),
    reason="GLM-5.3-Flash dense prefill is specific to gfx950",
)
@pytest.mark.parametrize(
    (
        "q_dtype",
        "num_tokens",
        "num_slots",
        "topk",
        "valid_topk",
        "expected_reduce_calls",
    ),
    [
        pytest.param(torch.bfloat16, 1, 2051, 2051, 2048, 0, id="bf16"),
        pytest.param(torch.float8_e4m3fn, 1, 2051, 2051, 2048, 1, id="e4m3"),
        pytest.param(torch.float8_e5m2, 1, 2051, 2051, 2048, 1, id="e5m2"),
        pytest.param(torch.float8_e4m3fn, 1, 256, 256, 256, 0, id="e4m3-unsplit"),
        pytest.param(
            torch.float8_e4m3fn,
            512,
            2051,
            2051,
            1,
            0,
            id="e4m3-large-prefill",
        ),
    ],
)
def test_dsa_prefill_glm53_flash_dense_mfma(
    monkeypatch: pytest.MonkeyPatch,
    q_dtype: torch.dtype,
    num_tokens: int,
    num_slots: int,
    topk: int,
    valid_topk: int,
    expected_reduce_calls: int,
) -> None:
    device = "cuda"
    num_heads = 16
    kv_lora_rank = 512
    qk_nope_head_dim = 256
    generator = _generator(device, 1202)

    q = _randn_bf16(
        (num_tokens, num_heads, kv_lora_rank), device=device, generator=generator
    ).to(q_dtype)
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank), device=device, generator=generator
    ).to(q_dtype)
    topk_slots = torch.full((num_tokens, topk), -1, device=device, dtype=torch.int32)
    selected_slots = torch.randperm(num_slots, device=device, generator=generator)[
        :valid_topk
    ]
    topk_slots[:, :valid_topk] = selected_slots
    topk_lens = torch.full((num_tokens,), valid_topk, device=device, dtype=torch.int32)
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim)

    mfma_calls = 0
    reduce_calls = 0
    mfma_kernel = gfx950_dsa_backend._dsa_dense_mfma_kv_kernel
    reduce_kernel = gfx950_dsa_backend._dsa_dense_mfma_reduce_kernel

    class _TrackedMfmaKernel:
        def __getitem__(self, grid):
            launch = mfma_kernel[grid]

            def track_launch(*args, **kwargs):
                nonlocal mfma_calls
                mfma_calls += 1
                return launch(*args, **kwargs)

            return track_launch

    class _TrackedReduceKernel:
        def __getitem__(self, grid):
            launch = reduce_kernel[grid]

            def track_launch(*args, **kwargs):
                nonlocal reduce_calls
                reduce_calls += 1
                return launch(*args, **kwargs)

            return track_launch

    monkeypatch.setattr(
        gfx950_dsa_backend, "_dsa_dense_mfma_kv_kernel", _TrackedMfmaKernel()
    )
    monkeypatch.setattr(
        gfx950_dsa_backend,
        "_dsa_dense_mfma_reduce_kernel",
        _TrackedReduceKernel(),
    )
    out = gluon_dsa_prefill(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=0,
        softmax_scale=softmax_scale,
        page_size=64,
    )
    ref = torch_dsa_sparse_attention(
        q,
        kv_cache,
        torch.empty((num_slots, 0), device=device, dtype=q_dtype),
        topk_slots,
        topk_lens,
        softmax_scale,
    )

    assert mfma_calls == 1
    assert reduce_calls == expected_reduce_calls
    assert out.shape == (num_tokens, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()),
    reason="GLM-5.3-Flash padded prefill requires AMD CDNA4 or CDNA5",
)
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
def test_dsa_prefill_glm53_flash_zero_length_rows_are_zero(dtype: torch.dtype) -> None:
    device = "cuda"
    tokens = 4
    num_heads = 16
    num_slots = 64
    topk = 2051
    kv_lora_rank = 512
    generator = _generator(device, 1203)
    q = _randn_bf16(
        (tokens, num_heads, kv_lora_rank),
        device=device,
        generator=generator,
    )
    q[2:].fill_(float("nan"))
    kv_cache = _randn_bf16(
        (num_slots, kv_lora_rank),
        device=device,
        generator=generator,
    )
    kv_cache[0].fill_(float("nan"))
    q = q.to(dtype)
    kv_cache = kv_cache.to(dtype)
    topk_slots = torch.full(
        (tokens, topk),
        -1,
        device=device,
        dtype=torch.int32,
    )
    topk_lens = torch.tensor([16, 12, 0, 0], device=device, dtype=torch.int32)
    for row, length in enumerate(topk_lens[:2].tolist()):
        topk_slots[row, :length] = (
            torch.randperm(
                num_slots - 1,
                generator=generator,
                device=device,
            )[:length]
            + 1
        )
    softmax_scale = kv_lora_rank**-0.5

    out = gluon_dsa_prefill(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=256,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=0,
        softmax_scale=softmax_scale,
        page_size=64,
    )

    for row, length in enumerate(topk_lens[:2].tolist()):
        selected = kv_cache[topk_slots[row, :length].long()].float()
        probs = torch.softmax(q[row].float() @ selected.T * softmax_scale, dim=-1)
        torch.testing.assert_close(
            out[row].float(),
            probs @ selected,
            rtol=8e-2,
            atol=8e-2,
        )
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[2:]).item() == 0


@pytest.mark.parametrize(
    "case",
    _GLM52_DSA_CASES,
    ids=lambda case: case.name,
)
def test_dsa_glm52_selected_attention_cases(case: _DSACase) -> None:
    device = "cuda"
    page_size = 64
    gen = _generator(device, case.seed)
    visible_ranges, num_slots = _dsa_visible_ranges(case, device)
    tokens = len(visible_ranges)
    q = _randn_bf16(
        (tokens, case.num_heads, case.kv_lora_rank + case.qk_rope_head_dim),
        device=device,
        generator=gen,
    )
    latent = _randn_bf16((num_slots, case.kv_lora_rank), device=device, generator=gen)
    rope = _randn_bf16((num_slots, case.qk_rope_head_dim), device=device, generator=gen)
    topk_slots, topk_lens = _make_selected_topk_slots(
        case, visible_ranges, device=device, generator=gen
    )
    _assert_slots_visible(topk_slots, topk_lens, visible_ranges)

    kv_cache = None
    sparse_kv_cache = None
    if case.kv_layout == "dense":
        kv_cache = torch.cat([latent, rope], dim=-1).contiguous()
        reference_latent = kv_cache[:, : case.kv_lora_rank]
        reference_rope = kv_cache[:, case.kv_lora_rank :]
    elif case.kv_layout == "sparse":
        sparse_kv_cache, reference_latent = dsa_pack_fp8_sparse_kv(latent, rope)
        reference_rope = rope
    else:
        raise AssertionError(f"unknown DSA KV layout {case.kv_layout!r}")

    softmax_scale = 1.0 / math.sqrt(case.qk_nope_head_dim + case.qk_rope_head_dim)
    common_kwargs = {
        "q": q,
        "kv_cache": kv_cache,
        "sparse_kv_cache": sparse_kv_cache,
        "topk_slots": topk_slots,
        "topk_lens": topk_lens,
        "max_seqlen_k": max(len(visible_range) for visible_range in visible_ranges),
        "qk_nope_head_dim": case.qk_nope_head_dim,
        "kv_lora_rank": case.kv_lora_rank,
        "qk_rope_head_dim": case.qk_rope_head_dim,
        "softmax_scale": softmax_scale,
        "page_size": page_size,
    }
    if case.mode == "decode":
        out = gluon_dsa_decode(q_len_per_req=case.q_len_per_req, **common_kwargs)
    else:
        out = gluon_dsa_prefill(**common_kwargs)

    ref = torch_dsa_sparse_attention(
        q,
        reference_latent,
        reference_rope,
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    assert out.shape == (tokens, case.num_heads, case.kv_lora_rank)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


@pytest.mark.skipif(
    not is_cdna4(), reason="the cache offset widths are specific to gfx950"
)
@pytest.mark.parametrize("wide", (False, True), ids=("uint32", "pointer"))
def test_dsa_fp8_reads_cache_rows_past_2gib(
    wide: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A serving latent cache spans more than 2**31 bytes. Keys past that
    offset read exactly as the same keys at the cache's start."""
    device = "cuda"
    kv_lora_rank, qk_rope_head_dim, qk_nope_head_dim = 512, 64, 128
    dim = kv_lora_rank + qk_rope_head_dim
    ctx, topk = 1000, 2048
    num_slots = 2**31 // dim + ctx
    if wide:
        monkeypatch.setattr(
            gfx950_dsa_backend, "_kv_needs_wide_offsets", lambda kv_cache: True
        )
    gen = _generator(device, 7)
    kv_cache = torch.empty((num_slots, dim), device=device, dtype=torch.float8_e4m3fn)
    # E4M3 NaN wherever no key lives.
    kv_cache.view(torch.uint8).fill_(0x7F)
    rows = torch.arange(ctx, device=device, dtype=torch.int32)
    values = _randn_bf16((ctx, dim), device=device, generator=gen).to(
        torch.float8_e4m3fn
    )
    kv_cache[rows.long()] = values
    kv_cache[(num_slots - ctx + rows).long()] = values
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    sizes = {
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "qk_nope_head_dim": qk_nope_head_dim,
        "softmax_scale": softmax_scale,
        "page_size": 64,
    }

    def selection(first: int, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
        slots[:, :ctx] = first + rows
        return slots, torch.full((tokens,), ctx, device=device, dtype=torch.int32)

    for launch, tokens in ((gluon_dsa_decode, 2), (gluon_dsa_prefill, 64)):
        q = _randn_bf16((tokens, 8, dim), device=device, generator=gen).to(
            torch.float8_e4m3fn
        )
        low, high = (
            launch(
                q=q,
                kv_cache=kv_cache,
                sparse_kv_cache=None,
                topk_slots=slots,
                topk_lens=lens,
                max_seqlen_k=ctx,
                **sizes,
            )
            for slots, lens in (
                selection(0, tokens),
                selection(num_slots - ctx, tokens),
            )
        )
        ref = torch_dsa_sparse_attention(
            q,
            values[:, :kv_lora_rank],
            values[:, kv_lora_rank:],
            *selection(0, tokens),
            softmax_scale,
        )
        torch.testing.assert_close(low.float(), ref.float(), rtol=8e-2, atol=8e-2)
        torch.testing.assert_close(high, low, rtol=0.0, atol=0.0)

    # Two rows take the dense core's records, 96 rows of 96 heads the row
    # records.
    for tokens, local_heads in ((2, 8), (96, 12)):
        q = _randn_bf16((8, tokens, local_heads, dim), device=device, generator=gen).to(
            torch.float8_e4m3fn
        )
        assert gfx950_dsa_backend._use_row_records(
            tokens=tokens,
            heads=8 * local_heads,
            q_dtype=q.dtype,
            kv_dtype=kv_cache.dtype,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
        ) == (tokens == 96)
        low, high = (
            gfx950_dsa_backend.launch_gluon_dsa_decode_dcp_records_gfx950(
                q=q, kv_cache=kv_cache, topk_slots=slots, topk_lens=lens, **sizes
            )
            for slots, lens in (
                selection(0, tokens),
                selection(num_slots - ctx, tokens),
            )
        )
        assert torch.isfinite(low.view(torch.bfloat16)[..., :kv_lora_rank]).all()
        assert torch.isfinite(low.view(torch.float32)[..., -1]).all()
        torch.testing.assert_close(high, low, rtol=0, atol=0)
