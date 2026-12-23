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
from utils import assert_no_triton_compile, is_cdna4

pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import attention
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


@pytest.mark.parametrize("topk", (2048, 2051))
@pytest.mark.parametrize(
    ("rows", "splits", "native_core_splits"),
    (
        (1, 32, 32),
        (2, 32, 32),
        (4, 32, 32),
        (8, 32, 32),
        (16, 32, 32),
        (32, 16, 8),
        (64, 8, 4),
    ),
)
def test_dsa_decode_split_schedule(
    topk: int, rows: int, splits: int, native_core_splits: int
) -> None:
    schedule = dict(
        num_heads=8,
        topk_width=topk,
        max_seqlen_k=topk,
        qk_rope_head_dim=64,
    )
    for is_fp8, native_fp8, split_bf16, prefill_splits, decode_splits in (
        (False, False, True, 1, splits),
        (False, False, False, 1, 1),
        (True, False, False, splits, splits),
        (True, True, False, splits, native_core_splits),
    ):
        for is_prefill, expected in ((False, decode_splits), (True, prefill_splits)):
            plan = attention._decode_plan(
                num_tokens=rows,
                returns_lse=False,
                is_fp8=is_fp8,
                native_fp8=native_fp8,
                split_bf16=split_bf16,
                is_prefill=is_prefill,
                **schedule,
            )
            assert plan.splits == expected

    bf16 = torch.bfloat16
    assert (
        attention._projected_value_plan(
            tokens=rows,
            heads=8,
            topk=topk,
            q_dtype=bf16,
            kv_dtype=bf16,
            qk_rope_head_dim=64,
            value_head_dim=256,
            kv_lora_rank=512,
        ).splits
        == splits
    )
    for kv_dtype in _DTYPE_IDS:
        assert (
            attention.gluon_dsa_decode_dcp_records_workspace_bytes_gfx950(
                tokens=rows,
                heads=8,
                topk=topk,
                q_dtype=bf16,
                kv_dtype=kv_dtype,
                qk_rope_head_dim=64,
                kv_lora_rank=512,
            )
            == rows * 8 * 257 * 4
        )
        if kv_dtype != bf16:
            # The base's internal projected launcher used the occupancy rule.
            # Serving did not register BF16 query inputs for that launcher.
            assert (
                attention._projected_value_plan(
                    tokens=rows,
                    heads=8,
                    topk=topk,
                    q_dtype=bf16,
                    kv_dtype=kv_dtype,
                    qk_rope_head_dim=64,
                    value_head_dim=256,
                    kv_lora_rank=512,
                ).splits
                == splits
            )


@pytest.mark.parametrize(
    ("heads", "rope", "rows", "topk", "is_prefill", "splits"),
    (
        (8, 0, 1, 2048, False, 16),
        (32, 64, 32, 2048, False, 8),
        (8, 0, 1, 512, False, 1),
        (8, 64, 1, 256, False, 1),
        (8, 64, 512, 2048, False, 1),
        (16, 0, 16, 2048, True, 16),
        (16, 0, 64, 2051, True, 4),
        (16, 0, 32, 2048, True, 1),
        (16, 64, 64, 2051, True, 1),
    ),
)
def test_dsa_bf16_split_tile_geometry(
    heads: int, rope: int, rows: int, topk: int, is_prefill: bool, splits: int
) -> None:
    assert (
        attention._select_num_kv_splits(
            num_tokens=rows,
            num_heads=heads,
            topk_width=topk,
            max_seqlen_k=topk,
            is_fp8=False,
            native_fp8=False,
            split_bf16=True,
            qk_rope_head_dim=rope,
            is_prefill=is_prefill,
        )
        == splits
    )


@pytest.mark.parametrize(
    ("rows", "plain_splits", "projected_splits"), ((16, 16, 16), (64, 4, 8))
)
def test_dsa_bf16_16_head_no_rope_keeps_base_counts(
    rows, plain_splits, projected_splits
):
    assert (
        attention._select_num_kv_splits(
            num_tokens=rows,
            num_heads=16,
            topk_width=2048,
            max_seqlen_k=2048,
            is_fp8=False,
            native_fp8=False,
            split_bf16=True,
            qk_rope_head_dim=0,
            is_prefill=False,
        )
        == plain_splits
    )
    assert (
        attention._projected_value_plan(
            tokens=rows,
            heads=16,
            topk=2048,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            qk_rope_head_dim=0,
            value_head_dim=256,
            kv_lora_rank=512,
        ).splits
        == projected_splits
    )


@pytest.mark.parametrize("returns_lse", [False, True])
@pytest.mark.parametrize(
    "prefill, heads, rope, bf16, native_fp8, core",
    [
        (True, 64, 64, True, False, "prefill_bf16"),
        (False, 64, 64, True, False, "dense"),
        (True, 8, 64, True, False, "dense"),
        (True, 32, 64, True, False, "dense"),
        (True, 64, 0, True, False, "dense"),
        (True, 64, 64, False, False, "dense"),
        (True, 64, 64, False, True, "prefill_fp8"),
    ],
)
def test_prefill_bf16_plan(returns_lse, prefill, heads, rope, bf16, native_fp8, core):
    plan = attention._decode_plan(
        num_tokens=1024,
        returns_lse=returns_lse,
        num_heads=heads,
        topk_width=2048,
        max_seqlen_k=2048,
        is_prefill=prefill,
        qk_rope_head_dim=rope,
        split_bf16=bf16,
        is_fp8=native_fp8,
        native_fp8=native_fp8,
    )
    assert plan == attention._CorePlan(core, 1, 1)


@pytest.mark.parametrize("returns_lse", [False, True])
@pytest.mark.parametrize("heads, block_h, grid_y", [(32, 16, 2), (64, 64, 1)])
def test_prefill_bf16_launch(monkeypatch, returns_lse, heads, block_h, grid_y):
    launches = []

    class CaptureKernel:
        def __getitem__(self, grid):
            def launch(*args, **meta):
                launches.append((grid(meta), meta))

            return launch

    monkeypatch.setattr(attention, "_dsa_dense_mfma_kv_kernel", CaptureKernel())
    launch_gluon_dsa_prefill_gfx950(
        q=torch.empty((1024, heads, 576), dtype=torch.bfloat16),
        kv_cache=torch.empty((512, 576), dtype=torch.bfloat16),
        sparse_kv_cache=None,
        topk_slots=torch.empty((1024, 512), dtype=torch.int32),
        topk_lens=torch.empty(1024, dtype=torch.int32),
        max_seqlen_k=512,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1 / 16,
        page_size=64,
        return_lse=returns_lse,
        warm_split_variants=True,
    )
    for rows, (grid, meta) in zip((1, 1024), launches, strict=True):
        assert grid == (rows, grid_y, 1)
        assert (meta["BLOCK_H"], meta["TILE_K"], meta["num_warps"]) == (block_h, 32, 4)
        assert meta["STORE_LSE"] == returns_lse


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_cdna4(), reason="requires gfx950"
)
@pytest.mark.parametrize("returns_lse", [False, True])
# A 2048-key selection runs 64 key tiles through both KV buffers.
@pytest.mark.parametrize("topk", [512, 2048])
def test_prefill_64_head_bit_identity(returns_lse, topk):
    lengths = torch.tensor(
        [0, 1, 31, 32, 33, 65, 127, topk], device="cuda", dtype=torch.int32
    )
    slots = torch.randint(512, (len(lengths), topk), device="cuda", dtype=torch.int32)
    slots[:, 17] = -1
    q = torch.randn((len(lengths), 64, 576), device="cuda", dtype=torch.bfloat16)
    kv = torch.randn((512, 576), device="cuda", dtype=torch.bfloat16)

    def run(query):
        result = launch_gluon_dsa_prefill_gfx950(
            q=query,
            kv_cache=kv,
            sparse_kv_cache=None,
            topk_slots=slots[: len(query)],
            topk_lens=lengths[: len(query)],
            max_seqlen_k=topk,
            qk_nope_head_dim=192,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            softmax_scale=1 / 16,
            page_size=64,
            return_lse=returns_lse,
        )
        return result if returns_lse else (result,)

    run(q[:1])
    with assert_no_triton_compile(attention._dsa_dense_mfma_kv_kernel):
        actual = run(q)
    for i, block in enumerate(q.split(8, dim=1)):
        for output, expected in zip(actual, run(block), strict=True):
            part = output[:, i * 8 : (i + 1) * 8]
            assert torch.equal(part.view(torch.uint8), expected.view(torch.uint8))
