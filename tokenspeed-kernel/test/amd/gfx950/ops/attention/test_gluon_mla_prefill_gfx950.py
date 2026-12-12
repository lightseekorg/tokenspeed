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

"""Coverage for the gfx950 MLA prefill kernels.

Most tests run both gluon_mla_prefill_gfx950 and gluon_mla_prefill_8wave_gfx950
on FP8 inputs. Every call names its kernel, so shapes that selection would send
to the other kernel still run it; the default selection is covered by
test_kernel_api_selection.py.
"""

from __future__ import annotations

import importlib
import re
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.attention.mla import mla_prefill
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

platform = current_platform()
pytestmark = pytest.mark.skipif(not platform.is_cdna4, reason="gfx950 MLA pipeline")
# Kernel name -> module under tokenspeed_kernel_amd.ops.gfx950.attention.mla
# that defines it and its launch_<name> launcher.
_KERNEL_MODULES = {
    "gluon_mla_prefill_gfx950": "prefill",
    "gluon_mla_prefill_8wave_gfx950": "prefill_8wave",
}
_KERNELS = list(_KERNEL_MODULES)
_FP8_DTYPES = [torch.float8_e4m3fn, torch.float8_e5m2]
# FP8 rounds P to 3 (E4M3) or 2 (E5M2) mantissa bits before the PV MFMA.
_OUT_TOLS = {torch.float8_e4m3fn: 6e-2, torch.float8_e5m2: 1e-1}
_LSE_TOL = 1e-3


def _randn(shape, dtype, device):
    # torch.randn has no FP8 kernels; round a BF16 sample instead.
    return torch.randn(shape, dtype=torch.bfloat16, device=device).to(dtype)


def _kernel_module(kernel):
    return importlib.import_module(
        f"tokenspeed_kernel_amd.ops.gfx950.attention.mla.{_KERNEL_MODULES[kernel]}"
    )


def _params(cases):
    """pytest params named after their values, with short kernel names."""
    short = {_KERNELS[0]: "4wave", _KERNELS[1]: "8wave"}
    return [
        pytest.param(
            *case,
            id="-".join(short.get(v, str(v).removeprefix("torch.")) for v in case),
        )
        for case in cases
    ]


# Each kernel runs every output dtype once. Per kernel, the input dtype, head
# count and causal flag form an orthogonal array, and the other kernel takes
# the complement, so every value pair of those axes runs on each kernel.
@pytest.mark.parametrize(
    "kernel,dtype,out_dtype,num_heads,is_causal",
    _params(
        [
            (_KERNELS[0], torch.float8_e4m3fn, torch.float16, 12, False),
            (_KERNELS[0], torch.float8_e4m3fn, torch.bfloat16, 128, True),
            (_KERNELS[0], torch.float8_e5m2, torch.float32, 12, True),
            (_KERNELS[0], torch.float8_e5m2, torch.float64, 128, False),
            (_KERNELS[1], torch.float8_e5m2, torch.float16, 128, True),
            (_KERNELS[1], torch.float8_e5m2, torch.bfloat16, 12, False),
            (_KERNELS[1], torch.float8_e4m3fn, torch.float32, 128, False),
            (_KERNELS[1], torch.float8_e4m3fn, torch.float64, 12, True),
        ]
    ),
)
def test_mla_prefill_gluon_strided_output(
    device, require, kernel, dtype, out_dtype, num_heads, is_causal
):
    require("attention", "mla_prefill", "gluon", dtype, "q")
    q = _randn((257, num_heads, 192), dtype, device)
    k = _randn((385, num_heads, 192), dtype, device)
    v = _randn((385, num_heads, 128), dtype, device)
    cu_q = torch.tensor([0, 257], dtype=torch.int32, device=device)
    cu_kv = torch.tensor([0, 385], dtype=torch.int32, device=device)
    storage = torch.full(
        (259, num_heads * 2, 130), float("nan"), dtype=out_dtype, device=device
    )
    destination = storage[1:-1, ::2, 1:-1]
    out, lse = mla_prefill(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        max_seqlen_q=257,
        max_seqlen_kv=385,
        softmax_scale=192**-0.5,
        is_causal=is_causal,
        return_lse=True,
        override=kernel,
        out=destination,
    )
    assert out is destination
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * (192**-0.5)
    if is_causal:
        rows = torch.arange(257, device=device) + 128
        cols = torch.arange(385, device=device)
        scores.masked_fill_(cols[None, :] > rows[:, None], -float("inf"))
    reference = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float())
    torch.testing.assert_close(
        out.float(), reference, rtol=_OUT_TOLS[dtype], atol=_OUT_TOLS[dtype]
    )
    torch.testing.assert_close(
        lse, scores.logsumexp(-1).transpose(0, 1), rtol=_LSE_TOL, atol=_LSE_TOL
    )
    # The unaligned column offset and untouched rows/heads catch over-wide stores.
    assert torch.isnan(storage[0]).all()
    assert torch.isnan(storage[-1]).all()
    assert torch.isnan(storage[:, 1::2]).all()
    assert torch.isnan(storage[:, :, 0]).all()
    assert torch.isnan(storage[:, :, -1]).all()


@pytest.mark.parametrize(
    "kernel,dtype,is_causal",
    _params(
        [
            (_KERNELS[0], torch.float8_e4m3fn, False),
            (_KERNELS[0], torch.float8_e5m2, True),
            (_KERNELS[1], torch.float8_e5m2, False),
            (_KERNELS[1], torch.float8_e4m3fn, True),
        ]
    ),
)
def test_mla_prefill_gluon_static_grid_graph(device, require, kernel, dtype, is_causal):
    require("attention", "mla_prefill", "gluon", dtype, "q")
    q = _randn((512, 12, 192), dtype, device)
    k = _randn((768, 12, 192), dtype, device)
    v = _randn((768, 12, 128), dtype, device)
    cu_q = torch.tensor([0, 64, 512], dtype=torch.int32, device=device)
    cu_kv = torch.tensor([0, 256, 768], dtype=torch.int32, device=device)
    assert _kernel_module(kernel).get_config(q=q, k=k).grid == (512,)

    def invoke():
        return mla_prefill(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            # FP8 launches clamp this bound to the query buffer's 512 tokens.
            max_seqlen_q=65536,
            max_seqlen_kv=512,
            softmax_scale=192**-0.5,
            is_causal=is_causal,
            return_lse=True,
            override=kernel,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_out, actual_lse = invoke()
    # A captured launch must cover different ragged splits of the same buffers.
    for lengths in ([0, 64, 512], [0, 256, 512], [0, 1, 512], [0, 0, 512]):
        cu_q.copy_(torch.tensor(lengths, dtype=torch.int32, device=device))
        expected_out, expected_lse = invoke()
        graph.replay()
        torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
        torch.testing.assert_close(actual_lse, expected_lse, rtol=0, atol=0)


# The clamp depends only on the input width (and the kernel).
@pytest.mark.parametrize(
    "kernel,dtype",
    _params(
        [
            (_KERNELS[0], torch.float16),
            (_KERNELS[0], torch.float8_e4m3fn),
            (_KERNELS[1], torch.bfloat16),
            (_KERNELS[1], torch.float8_e5m2),
        ]
    ),
)
def test_mla_prefill_gluon_launch_runtime_bound(require, monkeypatch, kernel, dtype):
    # Launcher-level, so it also covers 16-bit inputs the 8-wave kernel is not
    # registered for.
    require("attention", "mla_prefill", "gluon", dtype, "q")
    module = _kernel_module(kernel)
    launcher = getattr(module, f"launch_{kernel}")
    launches = []

    class RecordLaunch:
        def __getitem__(self, grid):
            assert grid == (512,)

            def launch(*args, **kwargs):
                launches.append(kwargs)

            return launch

    monkeypatch.setattr(module, kernel, RecordLaunch())
    # The 4-wave kernel's 16-bit path keeps the caller's bound as is.
    clamps = dtype in _FP8_DTYPES or kernel == "gluon_mla_prefill_8wave_gfx950"
    for tokens in (144, 160, 256, 272, 512, 2048, 8192, 16384):
        q = torch.empty((tokens, 12, 192), dtype=dtype, device="meta")
        v = torch.empty((tokens, 12, 128), dtype=dtype, device="meta")
        cu = torch.empty((2,), dtype=torch.int32, device="meta")
        launcher(
            q,
            q,
            v,
            cu,
            cu,
            65536,
            65536,
            192**-0.5,
            is_causal=True,
            logit_cap=0.0,
            return_lse=False,
        )
        assert launches[-1]["max_seqlen_q"] == (tokens if clamps else 65536)
    # Crossing query-tile and persistent-cycle boundaries changes no constexpr.
    for launch in launches:
        launch.pop("max_seqlen_q")
    assert all(launch == launches[0] for launch in launches)


@pytest.mark.parametrize(
    "kernel,dtype,is_causal",
    _params(
        [
            (_KERNELS[0], torch.bfloat16, False),
            (_KERNELS[0], torch.float8_e4m3fn, True),
            (_KERNELS[1], torch.float8_e4m3fn, False),
            (_KERNELS[1], torch.bfloat16, True),
        ]
    ),
)
def test_mla_prefill_gluon_reuses_kernel_across_batch_and_query_sizes(
    device, require, kernel, is_causal, dtype
):
    require("attention", "mla_prefill", "gluon", dtype, "q")
    module = _kernel_module(kernel)
    launcher = getattr(module, f"launch_{kernel}")

    def invoke(batch, q_len):
        heads, kv_len = 12, 17
        q = torch.zeros((batch * q_len, heads, 192), dtype=dtype, device=device)
        k = torch.zeros((batch * kv_len, 1, 192), dtype=dtype, device=device)
        values = (torch.arange(batch, device=device) % 8).to(torch.float32)
        v = values.repeat_interleave(kv_len)[:, None, None].expand(-1, 1, 128)
        v = v.to(dtype).contiguous()
        cu_q = torch.arange(batch + 1, device=device, dtype=torch.int32) * q_len
        cu_kv = torch.arange(batch + 1, device=device, dtype=torch.int32) * kv_len
        out, lse = launcher(
            q,
            k,
            v,
            cu_q,
            cu_kv,
            q_len,
            kv_len,
            192**-0.5,
            is_causal=is_causal,
            logit_cap=0.0,
            return_lse=True,
        )
        expected = values.repeat_interleave(q_len)[:, None, None].expand_as(out)
        torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)
        visible = torch.full((q_len,), kv_len, device=device)
        if is_causal:
            visible = (
                torch.arange(q_len, device=device) + max(kv_len - q_len, 0) + 1
            ).clamp(max=kv_len)
        expected_lse = visible.float().log().repeat(batch)[:, None].expand_as(lse)
        torch.testing.assert_close(lse, expected_lse, rtol=1e-5, atol=1e-5)

    # Warm with one shape whose batch_size and max_seqlen_q are neither 1 nor
    # multiples of 16. Both are excluded from Triton's integer specialization,
    # so the values that would otherwise specialize must reuse this binary.
    invoke(2, 17)
    with assert_no_triton_compile(getattr(module, kernel)):
        for batch, q_len in ((1, 1), (1, 17), (2, 16), (16, 17), (16, 16)):
            invoke(batch, q_len)
        # Cross 512 // 12 batch slots and the compact/full query-slot boundary.
        for batch, q_len in (
            (3, 257),
            (41, 17),
            (42, 17),
            (43, 17),
            (48, 17),
            (3, 11009),
        ):
            invoke(batch, q_len)


_SCHEDULER_Q_LENS = {
    "257": (257,),
    "8193": (8193,),
    "11009": (11009,),
    # A zero-length request in a ragged batch.
    "ragged": (0, 1, 2048),
    "batch40": (257,) * 40,
}
# The causal scheduler packs min(batch, 512 // heads) batch slots and
# 512 // (batch_slots * heads) query slots, and compacts the launch when the
# query blocks (256 rows) fit in the query slots. The flat non-causal scheduler
# compacts when batch * heads * query blocks fit in 512 programs.
_SCHEDULER_CASES = [
    pytest.param(
        is_causal,
        num_heads,
        _SCHEDULER_Q_LENS[name],
        id=f"{is_causal}-{num_heads}-{name}",
    )
    for is_causal, num_heads, names in (
        # 42 query slots: compact through 33 blocks (8193), full at 44 (11009);
        # 40 requests leave one query slot each.
        (True, 12, ("257", "8193", "11009", "ragged", "batch40")),
        # Four query slots: compact at two blocks; 40 requests make ten
        # batch groups.
        (True, 128, ("257", "11009", "ragged", "batch40")),
        # 11009 is 528 work items, just past one per program.
        (False, 12, ("257", "11009", "ragged")),
        (False, 128, ("257", "batch40")),
    )
    for name in names
]


@pytest.mark.parametrize("kernel", _KERNELS)
@pytest.mark.parametrize("is_causal,num_heads,q_lens", _SCHEDULER_CASES)
def test_mla_prefill_gluon_scheduler_coverage(
    device, require, kernel, is_causal, num_heads, q_lens
):
    dtype = torch.float8_e4m3fn
    require("attention", "mla_prefill", "gluon", dtype, "q")
    q = torch.zeros((sum(q_lens), num_heads, 192), dtype=dtype, device=device)
    kv_len = 128
    k = torch.zeros((len(q_lens) * kv_len, 1, 192), dtype=dtype, device=device)
    values = torch.arange(kv_len, device=device).float() / kv_len
    v = values.repeat(len(q_lens))[:, None, None].expand(-1, 1, 128).to(dtype)
    cu_q = torch.tensor((0, *q_lens), dtype=torch.int32, device=device).cumsum(
        0, dtype=torch.int32
    )
    cu_kv = torch.arange(len(q_lens) + 1, dtype=torch.int32, device=device) * kv_len
    destination = torch.full(q.shape[:2] + (128,), float("nan"), device=device)
    output, lse = mla_prefill(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        max_seqlen_q=max(q_lens),
        max_seqlen_kv=kv_len,
        softmax_scale=192**-0.5,
        is_causal=is_causal,
        return_lse=True,
        override=kernel,
        out=destination,
    )
    # Uniform logits give exact prefix means. Short KV spans keep this scheduler
    # test inexpensive while covering multiple query cycles and batch groups.
    visible = torch.cat(
        [
            (
                (
                    torch.arange(length, device=device) + max(kv_len - length, 0) + 1
                ).clamp(max=kv_len)
                if is_causal
                else torch.full((length,), kv_len, device=device)
            )
            for length in q_lens
        ]
    ).long()
    expected = v[:kv_len, 0, 0].float().cumsum(0)[visible - 1] / visible
    torch.testing.assert_close(
        output, expected[:, None, None].expand_as(output), rtol=6e-3, atol=6e-3
    )
    torch.testing.assert_close(
        lse, visible.float().log()[:, None].expand_as(lse), rtol=1e-5, atol=1e-5
    )


_CAUSAL_CUTOFF_SHAPES = [(129, 65), (65, 129), (257, 193), (65, 0)]


# 16-bit and FP8 inputs use different query/key tiles, so each kernel runs
# every shape on one dtype of each width and one shape on the other two.
@pytest.mark.parametrize(
    "kernel,dtype,q_len,kv_len",
    _params(
        [
            *(
                (_KERNELS[0], dtype, *shape)
                for dtype in (torch.bfloat16, torch.float8_e4m3fn)
                for shape in _CAUSAL_CUTOFF_SHAPES
            ),
            (_KERNELS[0], torch.float16, 257, 193),
            (_KERNELS[0], torch.float8_e5m2, 129, 65),
            *(
                (_KERNELS[1], dtype, *shape)
                for dtype in (torch.float16, torch.float8_e5m2)
                for shape in _CAUSAL_CUTOFF_SHAPES
            ),
            (_KERNELS[1], torch.bfloat16, 65, 129),
            (_KERNELS[1], torch.float8_e4m3fn, 65, 0),
        ]
    ),
)
def test_mla_prefill_gluon_causal_cutoff(device, kernel, dtype, q_len, kv_len):
    launcher = getattr(_kernel_module(kernel), f"launch_{kernel}")
    storage_dtype = torch.float16 if dtype == torch.float16 else torch.bfloat16
    q = torch.zeros((q_len, 12, 192), dtype=dtype, device=device)
    # Poison the backing tail; masked loads must not admit keys past KV length.
    k_storage = torch.full(
        (kv_len + 64, 12, 192), float("nan"), dtype=storage_dtype, device=device
    )
    v_storage = torch.full(
        (kv_len + 64, 12, 128), float("nan"), dtype=storage_dtype, device=device
    )
    k_storage[:kv_len] = 0
    values = (torch.arange(kv_len, device=device) % 31 - 15).float() / 16
    v_storage[:kv_len] = values[:, None, None]
    k = k_storage.to(dtype)[:kv_len]
    v = v_storage.to(dtype)[:kv_len]
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_kv = torch.tensor([0, kv_len], dtype=torch.int32, device=device)
    out, lse = launcher(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        max_seqlen_q=q_len,
        max_seqlen_kv=kv_len,
        softmax_scale=192**-0.5,
        is_causal=True,
        return_lse=True,
        logit_cap=0.0,
    )
    # Zero logits give the exact prefix mean, capped at the last real key.
    visible = (torch.arange(q_len, device=device) + max(kv_len - q_len, 0) + 1).clamp(
        max=kv_len
    )
    expected = torch.zeros_like(out, dtype=torch.float32)
    if kv_len:
        expected = v.float().cumsum(dim=0)[visible - 1] / visible[:, None, None]
    torch.testing.assert_close(out.float(), expected, rtol=4e-3, atol=4e-3)
    expected_lse = visible.float().log()[:, None].expand_as(lse)
    torch.testing.assert_close(lse, expected_lse, rtol=1e-5, atol=1e-5)


# (changed_row, kv_len). The keys below move the running maximum of the
# q = +1 rows at tiles 0 and 4 and of the changed (q = -1) row at tiles 2, 3
# and 5. Lengths 129, 193, 257 and 321 put one of those jumps in the masked
# tail tile; 576 runs nine full tiles through two K/V-ring wraps, so each
# changed row also has to veto its wave's unchanged-maximum vote away from the
# tail.
_ONLINE_MAX_CASES = [
    (None, 1),
    (None, 64),
    (None, 65),
    (None, 256),
    (None, 257),
    (13, 129),
    (45, 193),
    (254, 321),
    (13, 576),
    (45, 576),
    (254, 576),
]


# Both FP8 formats share the tile loop; they alternate across the cases, and
# the two kernels take opposite formats for each case.
@pytest.mark.parametrize(
    "kernel,dtype,changed_row,kv_len",
    _params(
        (kernel, _FP8_DTYPES[(index + kernel_index) % 2], changed_row, kv_len)
        for kernel_index, kernel in enumerate(_KERNELS)
        for index, (changed_row, kv_len) in enumerate(_ONLINE_MAX_CASES)
    ),
)
def test_mla_prefill_gluon_online_max(
    device, require, kernel, dtype, changed_row, kv_len
):
    require("attention", "mla_prefill", "gluon", dtype, "q")
    q = torch.zeros((255, 2, 192), dtype=torch.bfloat16, device=device)
    k = torch.zeros((576, 2, 192), dtype=torch.bfloat16, device=device)
    v = torch.empty((576, 2, 128), dtype=torch.bfloat16, device=device)
    q[:, :, 0] = 1.0
    if changed_row is not None:
        # Non-leading rows in multiple waves, including the final active row.
        q[changed_row, 0, 0] = -1.0
    # Distinct values and changing maxima span several K/V-ring wraps, with a
    # rescale on every jump of the running maximum.
    tiles = (
        (64, 1),
        (64, 0.5),
        (-64, -1),
        (-128, -0.5),
        (128, 0.75),
        (-256, 0.25),
        (32, -0.75),
        (64, -0.25),
        (0, 0.5),
    )
    for tile, (key, value) in enumerate(tiles):
        k[tile * 64 : (tile + 1) * 64, :, 0] = key
        v[tile * 64 : (tile + 1) * 64, :, :64] = value
        v[tile * 64 : (tile + 1) * 64, :, 64:] = 0.5 * value + 0.25
    # Masked tail loads must not propagate values from outside the request.
    k[kv_len:] = float("nan")
    v[kv_len:] = float("nan")
    q, k, v = q.to(dtype), k.to(dtype)[:kv_len], v.to(dtype)[:kv_len]
    cu_q = torch.tensor([0, q.shape[0]], dtype=torch.int32, device=device)
    cu_kv = torch.tensor([0, kv_len], dtype=torch.int32, device=device)
    out, lse = mla_prefill(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        max_seqlen_q=q.shape[0],
        max_seqlen_kv=kv_len,
        softmax_scale=192**-0.5,
        is_causal=False,
        return_lse=True,
        override=kernel,
    )
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * (192**-0.5)
    expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float())
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(
        lse, scores.logsumexp(-1).transpose(0, 1), rtol=2e-5, atol=2e-5
    )


@pytest.mark.parametrize(
    "kernel,dtype,is_causal,q_len,kv_len,num_heads",
    _params(
        [
            (_KERNELS[0], torch.float8_e4m3fn, True, 64, 1000, 2),
            (_KERNELS[0], torch.float8_e5m2, True, 600, 600, 1),
            (_KERNELS[0], torch.float8_e5m2, False, 257, 257, 2),
            (_KERNELS[0], torch.float8_e4m3fn, False, 600, 600, 1),
            (_KERNELS[1], torch.float8_e5m2, True, 64, 1000, 2),
            (_KERNELS[1], torch.float8_e4m3fn, True, 257, 257, 2),
            (_KERNELS[1], torch.float8_e4m3fn, False, 64, 1000, 2),
            (_KERNELS[1], torch.float8_e5m2, False, 600, 600, 1),
        ]
    ),
)
def test_mla_prefill_gluon_repeated_launches(
    device, require, kernel, dtype, is_causal, q_len, kv_len, num_heads
):
    # Random logits with doubled keys move the running maximum in some waves
    # and not others. A short query block over a long prefix crosses both the
    # causal diagonal and the key tail. Any race on the K/V LDS buffers shows
    # up as launches that disagree bitwise.
    require("attention", "mla_prefill", "gluon", dtype, "q")
    torch.manual_seed(0)
    q = _randn((q_len, num_heads, 192), dtype, device)
    # Poison the backing tail; masked loads must not admit keys past KV length.
    k_storage = torch.full(
        (kv_len + 64, num_heads, 192), float("nan"), dtype=torch.bfloat16, device=device
    )
    v_storage = torch.full(
        (kv_len + 64, num_heads, 128), float("nan"), dtype=torch.bfloat16, device=device
    )
    k_storage[:kv_len] = 2 * torch.randn_like(k_storage[:kv_len])
    v_storage[:kv_len] = torch.randn_like(v_storage[:kv_len])
    k, v = k_storage.to(dtype)[:kv_len], v_storage.to(dtype)[:kv_len]
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_kv = torch.tensor([0, kv_len], dtype=torch.int32, device=device)

    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * (192**-0.5)
    if is_causal:
        rows = torch.arange(q_len, device=device) + max(kv_len - q_len, 0)
        cols = torch.arange(kv_len, device=device)
        scores.masked_fill_(cols[None, :] > rows[:, None], -float("inf"))
    expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float())
    expected_lse = scores.logsumexp(-1).transpose(0, 1)

    first = None
    for _ in range(4):
        out, lse = mla_prefill(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            max_seqlen_q=q_len,
            max_seqlen_kv=kv_len,
            softmax_scale=192**-0.5,
            is_causal=is_causal,
            return_lse=True,
            override=kernel,
        )
        torch.testing.assert_close(
            out.float(), expected, rtol=_OUT_TOLS[dtype], atol=_OUT_TOLS[dtype]
        )
        torch.testing.assert_close(lse, expected_lse, rtol=_LSE_TOL, atol=_LSE_TOL)
        if first is None:
            first = (out.clone(), lse.clone())
        else:
            torch.testing.assert_close(out, first[0], rtol=0, atol=0)
            torch.testing.assert_close(lse, first[1], rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,is_causal",
    _params([(torch.float8_e4m3fn, True), (torch.float8_e5m2, False)]),
)
def test_mla_prefill_gluon_kernels_agree(device, require, dtype, is_causal):
    # Both kernels stay reachable by name, e.g. for A/B runs.
    require("attention", "mla_prefill", "gluon", dtype, "q")
    torch.manual_seed(0)
    q_lens, kv_lens = (300, 5, 700), (300, 900, 700)
    q = _randn((sum(q_lens), 4, 192), dtype, device)
    k = _randn((sum(kv_lens), 4, 192), dtype, device)
    v = _randn((sum(kv_lens), 4, 128), dtype, device)
    cu_q = torch.tensor([0, 300, 305, 1005], dtype=torch.int32, device=device)
    cu_kv = torch.tensor([0, 300, 1200, 1900], dtype=torch.int32, device=device)
    (out, lse), (other_out, other_lse) = [
        mla_prefill(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            max_seqlen_q=max(q_lens),
            max_seqlen_kv=max(kv_lens),
            softmax_scale=192**-0.5,
            is_causal=is_causal,
            return_lse=True,
            override=kernel,
        )
        for kernel in _KERNELS
    ]
    torch.testing.assert_close(
        out.float(), other_out.float(), rtol=_OUT_TOLS[dtype], atol=_OUT_TOLS[dtype]
    )
    torch.testing.assert_close(lse, other_lse, rtol=_LSE_TOL, atol=_LSE_TOL)


@pytest.mark.parametrize(
    ("is_causal", "has_lse", "total_q", "total_kv", "pairs"),
    [
        (False, False, 512, 2048, 256 * 1024),
        # The last query row aligns with the last key.
        (True, True, 512, 2048, 256 * 1024 - 256 * 255 // 2),
        (True, True, 512, 512, 256 * 257 // 2),
        (False, False, 5, 5, 6.25),
        (True, True, 5, 5, 4.375),
        (True, True, 1, 0, 0),
    ],
)
def test_mla_prefill_gluon_launch_metadata(
    device, is_causal, has_lse, total_q, total_kv, pairs
):
    # Both kernels report through the same metadata function.
    module = _kernel_module("gluon_mla_prefill_gfx950")
    batch, heads = 2, 12
    fp8 = torch.float8_e4m3fn
    q = torch.empty((total_q, heads, 192), dtype=fp8, device=device)
    k = torch.empty((total_kv, heads, 192), dtype=fp8, device=device)
    v = torch.empty((total_kv, heads, 128), dtype=fp8, device=device)
    out = torch.empty((total_q, heads, 128), dtype=torch.bfloat16, device=device)
    lse = torch.empty((total_q, heads), dtype=torch.float32, device=device)

    metadata = module.prefill_launch_metadata(
        (512,),
        SimpleNamespace(name="prefill"),
        {
            "q_ptr": q,
            "k_ptr": k,
            "v_ptr": v,
            "output_ptr": out,
            "lse_ptr": lse,
            "batch_size": batch,
            "IS_CAUSAL": is_causal,
            "HAS_LSE": has_lse,
            "IS_FP8": True,
        },
    )

    tensor_bytes = q.numel() + k.numel() + v.numel() + out.numel() * 2
    assert metadata == {
        "name": "prefill",
        "flops8": 2 * batch * pairs * heads * (192 + 128),
        "bytes": tensor_bytes + (lse.numel() * 4 if has_lse else 0),
    }
    for kernel in _KERNELS:
        assert (
            getattr(_kernel_module(kernel), kernel).launch_metadata
            is module.prefill_launch_metadata
        )


def test_mla_prefill_8wave_votes_on_maxima_in_compiled_code():
    """The 8-wave kernel's maxima vote is code the compiler sees.

    The compiler inserts the wait states an asm block would hide, and the
    vote stays one compare against EXEC per online-softmax update (a
    wave-uniform scalar condition). Compiles for gfx950 without launching.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla import prefill_8wave

    config = prefill_8wave.get_config(
        q=torch.empty(1, 16, 192, dtype=torch.bfloat16),
        k=torch.empty(1, 16, 192, dtype=torch.bfloat16),
    )
    fn = prefill_8wave.gluon_mla_prefill_8wave_gfx950
    pointers = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "output_ptr": "*bf16",
        "lse_ptr": "*fp32",
        "cu_seqlens_q_ptr": "*i32",
        "cu_seqlens_kv_ptr": "*i32",
    }
    signature = dict(pointers, batch_size="i32", max_seqlen_q="i32")
    constexprs = {
        "Q_STRIDE_T": 16 * 192, "Q_STRIDE_H": 192, "K_STRIDE_T": 16 * 192, "K_STRIDE_H": 192,
        "V_STRIDE_T": 16 * 128, "V_STRIDE_H": 128, "O_STRIDE_T": 16 * 128, "O_STRIDE_H": 128,
        "LSE_STRIDE_T": 16, "LSE_STRIDE_H": 1, "N_HEADS": config.n_heads,
        "N_KV_HEADS": config.n_kv_heads, "HEAD_DIM": config.head_dim,
        "ROPE_DIM": config.rope_dim, "SM_SCALE": 0.0721, "IS_CAUSAL": True,
        "HAS_LSE": False, "BLOCK_M": config.block_m, "BLOCK_N": config.block_n,
        "NUM_WARPS": config.num_warps, "IS_FP8": False,
    }  # fmt: skip
    attrs = {
        (index,): [["tt.divisibility", 16]]
        for index, name in enumerate(fn.arg_names)
        if name in pointers
    }
    kernel = triton.compile(
        gluon._runtime.GluonASTSource(
            fn,
            {name: signature[name] for name in fn.arg_names if name in signature},
            constexprs=constexprs,
            attrs=attrs,
        ),
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options=dict(
            num_warps=config.num_warps,
            llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),),
            **extern_compile_options(),
        ),
    )
    assembly = kernel.asm["amdgcn"]
    asm_blocks = re.findall(r";;#ASMSTART(.*?);;#ASMEND", assembly, flags=re.S)
    assert not any("_cmp_" in block for block in asm_blocks)
    # One vote in each of the two online-softmax updates (masked and
    # unmasked tiles).
    assert assembly.count("s_cmp_eq_u64 vcc, exec") == 2
