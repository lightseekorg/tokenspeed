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

"""Check that live selected lengths leave sparse launch parameters unchanged."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (
    attention,
    index_candidates,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
    launch_gluon_dsa_decode_gfx950,
    launch_gluon_dsa_prefill_gfx950,
)

_LAUNCHES = {
    "decode": (launch_gluon_dsa_decode_gfx950, 8),
    # From 32 rows a native-FP8 decode with RoPE takes the decode core.
    "decode32": (launch_gluon_dsa_decode_gfx950, 32),
    "prefill": (launch_gluon_dsa_prefill_gfx950, 16),
}
_DTYPE_IDS = {
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
}


# Matching FP8 inputs run every launch and rope width (with rope, prefill takes
# the FP8 prefill kernel and a decode of 32 rows the decode core). BF16, mixed
# and mismatched FP8 inputs take the dense kernel and run one launch and rope
# width each.
@pytest.mark.parametrize(
    ("launch", "tokens", "q_dtype", "kv_dtype", "rope_dim"),
    [
        pytest.param(
            *_LAUNCHES[name],
            q_dtype,
            kv_dtype,
            rope_dim,
            id=f"{name}-{_DTYPE_IDS[q_dtype]}x{_DTYPE_IDS[kv_dtype]}-rope{rope_dim}",
        )
        for name, q_dtype, kv_dtype, rope_dim in [
            *(
                (name, dtype, dtype, rope_dim)
                for dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
                for name in _LAUNCHES
                for rope_dim in (0, 64)
            ),
            ("decode", torch.bfloat16, torch.bfloat16, 64),
            ("prefill", torch.bfloat16, torch.bfloat16, 0),
            ("prefill", torch.bfloat16, torch.float8_e4m3fn, 64),
            ("decode", torch.float8_e5m2, torch.bfloat16, 0),
            ("prefill", torch.float8_e4m3fn, torch.float8_e5m2, 64),
        ]
    ],
)
def test_dense_launch_parameters_ignore_live_length(
    monkeypatch: pytest.MonkeyPatch,
    launch: Callable[..., torch.Tensor],
    tokens: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    rope_dim: int,
) -> None:
    launches: list[tuple[str, torch.Size, tuple[int, int, int], dict[str, Any]]] = []

    class CaptureKernel:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, grid: Any) -> Any:
            def launch(*args: Any, **kwargs: Any) -> None:
                launches.append(
                    (
                        self.name,
                        args[2].shape,
                        grid({"BLOCK_H": kwargs["BLOCK_H"]}),
                        kwargs,
                    )
                )

            return launch

    class IgnoreReduce:
        def __getitem__(self, grid: Any) -> Any:
            del grid
            return lambda *args, **kwargs: None

    monkeypatch.setattr(
        attention, "_dsa_dense_mfma_kv_kernel", CaptureKernel("dense_mfma")
    )
    monkeypatch.setattr(
        attention, "_dsa_sparse_prefill_fp8_kernel", CaptureKernel("prefill_fp8")
    )
    monkeypatch.setattr(
        attention, "_dsa_sparse_decode_fp8_kernel", CaptureKernel("decode_fp8")
    )
    monkeypatch.setattr(attention, "_dsa_dense_mfma_reduce_kernel", IgnoreReduce())

    q = torch.empty((tokens, 16, 512 + rope_dim), dtype=q_dtype)
    kv = torch.empty((2051, 512 + rope_dim), dtype=kv_dtype)
    slots = torch.zeros((tokens, 2051), dtype=torch.int32)
    lengths = torch.empty((tokens,), dtype=torch.int32)

    for live_length, max_seqlen_k in (
        (0, 0),
        (13, 13),
        (63, 63),
        (64, 64),
        (65, 65),
        (2048, 50_000),
        (2051, 50_000),
    ):
        lengths.fill_(live_length)
        launch(
            q=q,
            kv_cache=kv,
            sparse_kv_cache=None,
            topk_slots=slots,
            topk_lens=lengths,
            max_seqlen_k=max_seqlen_k,
            qk_nope_head_dim=256,
            kv_lora_rank=512,
            qk_rope_head_dim=rope_dim,
            softmax_scale=1.0,
            page_size=64,
        )

    assert len(launches) == 7
    assert all(launch == launches[0] for launch in launches[1:])
    kernel, width, grid, constants = launches[0]
    assert width == torch.Size((tokens, 2051))
    assert grid[0] == tokens
    assert constants["SPLIT_KV"] == (grid[2] > 1)
    native_fp8 = q_dtype == kv_dtype and q_dtype in attention._FP8_DTYPES
    is_prefill = launch is launch_gluon_dsa_prefill_gfx950
    if not is_prefill and tokens >= 32 and native_fp8 and rope_dim == 64:
        assert kernel == "decode_fp8"
        assert constants["NATIVE_E5M2"] == (q_dtype == torch.float8_e5m2)
        # One program a CU with two KV stages over 32-head blocks.
        assert grid == (tokens, 1, 8)
        assert constants["KV_STAGES"] == 2 and constants["waves_per_eu"] == 1
        return
    if is_prefill and native_fp8 and rope_dim == 64:
        assert kernel == "prefill_fp8"
        assert constants["NATIVE_E5M2"] == (q_dtype == torch.float8_e5m2)
        # Four CTAs per CU, whatever the selection width.
        assert constants["waves_per_eu"] == 4
        assert "TOPK_STAGED" not in constants
        return
    assert kernel == "dense_mfma"
    assert "PHASED_E4M3" not in constants
    assert "COLUMN_PARALLEL" not in constants
    assert constants["CONVERT_INPUTS"] == (q_dtype != kv_dtype)
    assert constants["NATIVE_FP8"] == (
        q_dtype == kv_dtype and q_dtype in attention._FP8_DTYPES
    )
    assert constants["NATIVE_E5M2"] == (q_dtype == kv_dtype == torch.float8_e5m2)


def test_scalar_rank128_still_trims_selected_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    widths: list[int] = []

    def fake_dense(
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_slots: torch.Tensor,
        topk_lens: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kv_cache, topk_lens, kwargs
        widths.append(topk_slots.shape[1])
        return torch.empty((q.shape[0], q.shape[1], 512), dtype=torch.bfloat16)

    monkeypatch.setattr(attention, "_run_dense_kv_scalar", fake_dense)
    q = torch.empty((1, 16, 128), dtype=torch.bfloat16)
    kv = torch.empty((2051, 128), dtype=torch.bfloat16)
    slots = torch.zeros((1, 2051), dtype=torch.int32)
    lengths = torch.ones((1,), dtype=torch.int32)
    for max_seqlen_k in (511, 2051):
        attention.launch_gluon_dsa_decode_gfx950(
            q=q,
            kv_cache=kv,
            sparse_kv_cache=None,
            topk_slots=slots,
            topk_lens=lengths,
            max_seqlen_k=max_seqlen_k,
            qk_nope_head_dim=256,
            kv_lora_rank=128,
            qk_rope_head_dim=0,
            softmax_scale=1.0,
            page_size=64,
        )
    assert widths == [512, 2051]


@pytest.mark.parametrize(
    ("requests", "chunks", "compute_units", "expected"),
    [
        (1, 512, 256, 512),
        (4, 512, 256, 128),
        (8, 512, 256, 64),
        (15, 512, 256, 64),
        (16, 512, 256, 64),
        (24, 512, 256, 64),
        (32, 512, 256, 64),
        (64, 512, 256, 64),
        (16, 32, 256, 32),
    ],
)
def test_mxfp4_group_splits_keeps_64_split_floor(
    requests: int, chunks: int, compute_units: int, expected: int
) -> None:
    assert (
        index_candidates._mxfp4_group_splits(requests, chunks, compute_units)
        == expected
    )


@pytest.mark.parametrize(
    ("index_k_format", "query_group_size", "expect_rotate", "expect_splits"),
    [
        ("mxfp4", 4, True, 64),
        ("mxfp4", 1, False, None),
        ("fp8_scaled", 4, False, None),
    ],
)
def test_index_candidates_mxfp4_verify_launch_sets_rotate_and_splits(
    monkeypatch: pytest.MonkeyPatch,
    index_k_format: str,
    query_group_size: int,
    expect_rotate: bool,
    expect_splits: int | None,
) -> None:
    captured: list[tuple[tuple[int, int], dict[str, Any]]] = []

    class CaptureScorer:
        def __getitem__(self, grid: tuple[int, int]) -> Any:
            def launch(*args: Any, **kwargs: Any) -> None:
                del args
                captured.append((grid, kwargs))

            return launch

    monkeypatch.setattr(
        index_candidates, "gluon_dsa_decode_topk_fp8_rows_gfx950", CaptureScorer()
    )
    monkeypatch.setattr(index_candidates, "_device_compute_units", lambda _idx: 256)
    monkeypatch.setattr(
        index_candidates, "_fp8_rows_decode_splits", lambda *_args: 32
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    requests = 16
    rows = requests * query_group_size
    heads, page_size, columns = 32, 64, 512
    if index_k_format == "mxfp4":
        q = torch.empty((rows, heads, 64), dtype=torch.uint8)
        q_scales = torch.empty((rows, heads), dtype=torch.int32)
        cache = torch.empty((64 * page_size, 68), dtype=torch.uint8)
    else:
        q = torch.empty((rows, heads, 128), dtype=torch.float8_e4m3fn)
        q_scales = torch.empty((rows, heads), dtype=torch.float32)
        cache = torch.empty((64 * page_size, 132), dtype=torch.uint8)
    weights = torch.empty((rows, heads), dtype=torch.float32)
    pages = torch.zeros((rows, columns), dtype=torch.int32)
    lengths = torch.full((rows,), columns * page_size, dtype=torch.int32)

    index_candidates.launch_gluon_dsa_index_candidates_gfx950(
        q,
        q_scales,
        weights,
        cache,
        pages,
        lengths,
        page_size=page_size,
        softmax_scale=0.1,
        query_group_size=query_group_size,
        query_requests=None,
        request_count=None,
        index_k_format=index_k_format,
    )

    assert len(captured) == 1
    grid, kwargs = captured[0]
    assert kwargs["REQUEST_ROTATE"] is expect_rotate
    if expect_splits is not None:
        assert grid == (requests, expect_splits)
