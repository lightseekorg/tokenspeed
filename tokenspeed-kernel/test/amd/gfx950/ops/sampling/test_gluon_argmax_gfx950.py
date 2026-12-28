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

import functools

import pytest
import torch
from utils import (
    assert_warmup_covers,
    is_cdna4,
    is_cdna5,
    recorded_triton_launches,
)

MODEL_VOCABS = {
    "dsv4": 129280,  # V4 Pro/Flash and V4.1 Flash share the output vocabulary.
    "kimi_k3": 163840,
    "glm_5_3_flash": 154880,
}

if is_cdna4():
    from tokenspeed_kernel_amd.ops.gfx950.sampling import argmax as argmax_impl

    _ARCH = "gfx950"
    _argmax = functools.partial(
        argmax_impl.launch_gluon_argmax_gfx950, warm_variants=False
    )
elif is_cdna5():
    from tokenspeed_kernel_amd.ops.gfx1250.sampling import argmax as argmax_impl

    _ARCH = "gfx1250"
    _argmax = argmax_impl.launch_gluon_argmax_gfx1250
else:
    pytest.skip(
        "AMD CDNA4 or CDNA5 is required for Gluon argmax tests",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd import _scratch  # noqa: E402


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
def test_argmax_matches_torch_for_dtypes(dtype):
    torch.manual_seed(0xA950)
    x = torch.randn(8, 4096, device="cuda", dtype=dtype)
    out = _argmax(x, out=None)
    torch.testing.assert_close(out, torch.argmax(x, dim=-1), atol=0, rtol=0)


_DTYPE_IDS = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}


def _model_shape_cases():
    """Every _select_config bucket on gfx950 and gfx1250, with an odd M at
    each bucket boundary so non-power-of-two grids are exercised. fp16 and
    bf16 share tile geometry, so only bf16 and fp32 are exercised here.

    Each M takes every vocabulary, with the dtypes alternating so that M
    values sharing a bucket cover each vocabulary in both dtypes; single-row
    decode takes every combination."""
    bf16_first = (torch.bfloat16, torch.float32, torch.bfloat16)
    fp32_first = (torch.float32, torch.bfloat16, torch.float32)
    patterns = {
        1: None,
        2: fp32_first,
        3: bf16_first,
        5: bf16_first,
        17: fp32_first,
        64: bf16_first,
        65: fp32_first,
        129: bf16_first,
        513: fp32_first,
    }
    cases = []
    for M, dtypes in patterns.items():
        for i, (vocab, N) in enumerate(MODEL_VOCABS.items()):
            row_dtypes = (
                (torch.bfloat16, torch.float32) if dtypes is None else (dtypes[i],)
            )
            for dtype in row_dtypes:
                cases.append(
                    pytest.param(M, N, dtype, id=f"{M}-{_DTYPE_IDS[dtype]}-{vocab}")
                )
    return cases


@pytest.mark.parametrize("M,N,dtype", _model_shape_cases())
def test_argmax_matches_torch_for_model_shapes(M, N, dtype):
    torch.manual_seed(M ^ N)
    x = torch.randn(M, N, device="cuda", dtype=dtype)
    out = _argmax(x, out=None)
    torch.testing.assert_close(out, torch.argmax(x, dim=-1), atol=0, rtol=0)


@pytest.mark.parametrize(
    "M,N,dtype",
    [
        (1, MODEL_VOCABS["dsv4"], torch.float32),
        (4, MODEL_VOCABS["dsv4"], torch.float32),
        (8, MODEL_VOCABS["dsv4"], torch.float16),
        (128, MODEL_VOCABS["dsv4"], torch.bfloat16),
    ],
)
def test_argmax_all_nan_rows_return_sentinel(M, N, dtype):
    x = torch.full((M, N), float("nan"), device="cuda", dtype=dtype)
    out = _argmax(x, out=None)
    expected = torch.full((M,), -1, device="cuda", dtype=out.dtype)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


# The ties test below covers NaN-filled rows at larger batches.
@pytest.mark.parametrize("M", [4])
def test_argmax_ignores_nan_but_preserves_valid_negative_infinity(M):
    N = MODEL_VOCABS["dsv4"]
    x = torch.full((M, N), float("nan"), device="cuda", dtype=torch.float32)
    x[0, 123] = 0.5
    x[0, 456] = 1.0
    x[1].fill_(-float("inf"))
    x[2, 7] = 3.0
    x[2, 5] = 3.0

    out = _argmax(x, out=None)
    expected = torch.full((M,), -1, device="cuda", dtype=out.dtype)
    expected[:3] = torch.tensor([456, 0, 5], device="cuda", dtype=out.dtype)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_argmax_returns_first_index_on_ties():
    M, N = 4, 4096
    x = torch.full((M, N), -100.0, device="cuda", dtype=torch.float32)
    plant_positions = [
        [0, 7, 9],
        [3, 4],
        [128, 1024, 2048],
        [N - 1, 17],
    ]
    for row, positions in enumerate(plant_positions):
        for pos in positions:
            x[row, pos] = 0.0
    torch.testing.assert_close(
        _argmax(x, out=None), torch.argmax(x, dim=-1), atol=0, rtol=0
    )


@pytest.mark.parametrize("out_dtype", [torch.int32, torch.int64])
def test_argmax_writes_into_strided_caller_buffer(out_dtype):
    M, N = 8, 4096
    x = torch.randn(M, N, device="cuda", dtype=torch.float32)
    storage = torch.empty(M * 2, device="cuda", dtype=out_dtype)
    out = storage[::2]
    returned = _argmax(x, out=out)
    assert returned.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out.long(), torch.argmax(x, dim=-1), atol=0, rtol=0)


# M=16 routes through split scratch; M=256 is a one-stage launch without it.
@pytest.mark.parametrize("M", [16, 256])
def test_argmax_out_buffer_under_cuda_graph(M):
    N = MODEL_VOCABS["dsv4"]
    torch.manual_seed(M ^ N ^ 0xC0DE)
    x = 0.1 * torch.randn(M, N, device="cuda", dtype=torch.float32)
    out = torch.empty(M, dtype=torch.int32, device="cuda")

    _argmax(x, out=out)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _argmax(x, out=out)

    new_x = 0.1 * torch.randn_like(x)
    x.copy_(new_x)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out.long(), torch.argmax(x, dim=-1), atol=0, rtol=0)


@pytest.mark.parametrize(
    "M,N",
    [(1, 4097), (5, 129281), (65, 154880), (513, 8192), (513, 65537)],
)
def test_argmax_strided_rows_and_partial_tiles(M, N):
    x = torch.randn(M, N + 7, device="cuda", dtype=torch.float32)[:, :N]
    x[:, -1] = 100.0
    torch.testing.assert_close(
        _argmax(x, out=None), torch.argmax(x, dim=-1), atol=0, rtol=0
    )


# Each width and each batch in every dtype.
@pytest.mark.parametrize(
    "M,N,dtype",
    [
        pytest.param(M, N, dtype, id=f"{N}-{M}-{_DTYPE_IDS[dtype]}")
        for N, M, dtype in [
            (16385, 129, torch.float16),
            (16385, 513, torch.bfloat16),
            (16385, 129, torch.float32),
            (129281, 513, torch.float16),
            (129281, 129, torch.bfloat16),
            (129281, 513, torch.float32),
        ]
    ],
)
def test_argmax_masks_padding_with_negative_logits(M, N, dtype):
    # Offset each row and fill its padding with values that must not win.
    out_dtype = torch.int32
    storage = torch.full((M, N + 8), float("inf"), device="cuda", dtype=dtype)
    x = storage[:, 1 : N + 1]
    x.fill_(-2.0)
    x[:, -1] = -1.0
    x[0].fill_(float("nan"))
    x[1].fill_(-float("inf"))
    x[2, N // 2] = -1.0

    output_storage = torch.full((M * 2,), -7, device="cuda", dtype=out_dtype)
    out = output_storage[::2]
    returned = _argmax(x, out=out)
    assert returned is out
    expected = torch.full((M,), N - 1, device="cuda", dtype=out_dtype)
    expected[:3] = torch.tensor([-1, 0, N // 2], device="cuda", dtype=out_dtype)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert torch.all(output_storage[1::2] == -7)


@pytest.mark.parametrize("N", MODEL_VOCABS.values(), ids=MODEL_VOCABS.keys())
@pytest.mark.parametrize("M", [4, 16, 128, 512])
def test_argmax_ties_across_splits_and_infinities(M, N):
    x = torch.full((M, N), float("nan"), device="cuda")
    x[0, N // 32] = x[0, N - 1] = float("inf")
    x[1, N - 1] = -float("inf")
    x[2, N // 16] = x[2, N // 2] = 10.0
    expected = torch.full((M,), -1, device="cuda", dtype=torch.int64)
    expected[:3] = torch.tensor([N // 32, N - 1, N // 16], device="cuda")
    torch.testing.assert_close(_argmax(x, out=None), expected, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["small", "column_stride", "empty"])
def test_argmax_unsupported_inputs_preserve_torch_fallback(kind):
    x = torch.randn(4, 8192, device="cuda")
    if kind == "small":
        x = x[:, :17]
    elif kind == "column_stride":
        x = x[:, ::2]
    elif kind == "empty":
        x = x[:0]
    torch.testing.assert_close(
        _argmax(x, out=None), torch.argmax(x, dim=-1), atol=0, rtol=0
    )


def test_argmax_public_dispatch_and_repeated_graph_calls():
    from tokenspeed_kernel.ops.sampling import argmax
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    M, N = 4, MODEL_VOCABS["dsv4"]
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    outputs = [torch.empty(M, device="cuda", dtype=torch.int32) for _ in range(3)]
    selected = select_kernel(
        "sampling",
        "argmax",
        format_signature(logits=dense_tensor_format(x.dtype)),
        solution=None,
        override=None,
    )
    assert selected.name == f"gluon_argmax_{_ARCH}"
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        argmax(x, out=outputs[0], solution=None, override=None)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for out in outputs:
            returned = argmax(x, out=out, solution=None, override=None)
            assert returned is out
    for _ in range(10):
        x.normal_()
        graph.replay()
        expected = torch.argmax(x, dim=-1)
        for out in outputs:
            torch.testing.assert_close(out.long(), expected, atol=0, rtol=0)


def _cached_scratch(logits, stream):
    """The buffers ``stream`` keeps for launches of ``logits``' row count."""
    prefix = (logits.device.index, stream.cuda_stream, "warmed")
    return {
        key: buffer
        for key, buffer in _scratch._buffers.items()
        if key[:3] == prefix
        and key[3].startswith("argmax_")
        and key[4] == logits.shape[0]
    }


def test_argmax_concurrent_streams_use_independent_scratch():
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    xs = [torch.randn(4, MODEL_VOCABS["dsv4"], device="cuda") for _ in streams]
    outputs = [torch.empty(4, dtype=torch.int64, device="cuda") for _ in streams]
    scratch_pointers = []
    for stream, x, out in zip(streams, xs, outputs):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _argmax(x, out=out)
        cached = _cached_scratch(x, stream)
        assert cached
        scratch_pointers.append({buffer.data_ptr() for buffer in cached.values()})
    # Check ownership directly even if short kernels happen to run serially.
    assert scratch_pointers[0].isdisjoint(scratch_pointers[1])
    for _ in range(20):
        for stream, x, out in zip(streams, xs, outputs):
            with torch.cuda.stream(stream):
                _argmax(x, out=out)
    for stream in streams:
        stream.synchronize()
    for x, out in zip(xs, outputs):
        torch.testing.assert_close(out, torch.argmax(x, dim=-1), atol=0, rtol=0)


def test_argmax_first_capture_does_not_cache_graph_pool_scratch():
    x = torch.randn(7, MODEL_VOCABS["dsv4"], device="cuda")
    out = torch.empty(7, dtype=torch.int64, device="cuda")
    # Compile on a different stream, leaving the capture stream's scratch cold.
    _argmax(x, out=out)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    for key in _cached_scratch(x, stream):
        _scratch._buffers.pop(key)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _argmax(x, out=out)
    assert not _cached_scratch(x, stream)
    for _ in range(3):
        x.normal_()
        graph.replay()
        torch.testing.assert_close(out, torch.argmax(x, dim=-1), atol=0, rtol=0)
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.current_stream())
        _argmax(x, out=out)
    stream.synchronize()
    assert _cached_scratch(x, stream)
    torch.testing.assert_close(out, torch.argmax(x, dim=-1), atol=0, rtol=0)


# Qwen4-35B-A3B's 248320 columns also split the vocabulary at 65-128 rows.
_WARMUP_VOCABS = {**MODEL_VOCABS, "qwen4": 248320}


@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 warmup variants")
@pytest.mark.parametrize(
    "vocab", list(_WARMUP_VOCABS.values()), ids=list(_WARMUP_VOCABS)
)
@pytest.mark.parametrize("out_stride", [1, 3], ids=["contiguous_out", "strided_out"])
def test_warmup_covers_every_row_tier_and_output_dtype(vocab: int, out_stride: int):
    """Warmup covers every row tier and both output dtypes.

    Startup warms one launch. The sampler then launches any row count with
    its int32 buffer or the default int64 output, and each is its own binary.
    The buffer keeps the stride of the warmed launch, which is a compile-time
    value of the kernels.
    """
    logits = torch.randn(256, vocab, device="cuda", dtype=torch.bfloat16)

    def buffer(rows: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(rows * out_stride, dtype=dtype, device="cuda")[::out_stride]

    kernels = (
        argmax_impl.gluon_argmax_gfx950,
        argmax_impl.gluon_argmax_split_fixed_block_gfx950,
        argmax_impl.gluon_argmax_split_fixed_count_gfx950,
    )

    def run(rows: int) -> None:
        for out in (None, buffer(rows, torch.int32), buffer(rows, torch.int64)):
            result = argmax_impl.launch_gluon_argmax_gfx950(
                logits[:rows], out=out, warm_variants=False
            )
            torch.testing.assert_close(
                result.long(), torch.argmax(logits[:rows], dim=-1), atol=0, rtol=0
            )

    assert_warmup_covers(
        kernels,
        lambda: argmax_impl.launch_gluon_argmax_gfx950(
            logits[:4],
            out=buffer(4, torch.int64),
            warm_variants=True,
        ),
        run,
        (1, 2, 3, 4, 5, 8, 17, 32, 33, 48, 64, 65, 100, 128, 129, 256),
    )


# Shard widths that reach every tier of the key launch: one TP8 shard of
# Kimi K3's vocabulary, a TP2 shard (a fixed split count for one to four rows)
# and a shard wide enough to double the split width at 33 to 128 rows.
_KEY_SHARD_VOCABS = {
    "kimi_k3_tp8": MODEL_VOCABS["kimi_k3"] // 8,
    "kimi_k3_tp2": MODEL_VOCABS["kimi_k3"] // 2,
    "wide": 248320,
}


def _gfx950_argmax_kernels():
    return (
        argmax_impl.gluon_argmax_gfx950,
        argmax_impl.gluon_argmax_split_fixed_block_gfx950,
        argmax_impl.gluon_argmax_split_fixed_count_gfx950,
    )


def _portable_keys(logits: torch.Tensor, vocab_offset: int) -> torch.Tensor:
    """The argmax followed by the packing launch, which the key launch
    replaces bit for bit."""
    from tokenspeed_kernel.ops.sampling.triton.vocab_parallel_argmax import (
        vocab_parallel_argmax_keys,
    )

    out = torch.empty(logits.shape[0], dtype=torch.int64, device=logits.device)
    return vocab_parallel_argmax_keys(logits, vocab_offset=vocab_offset, out=out)


@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 key launch")
@pytest.mark.parametrize(
    "M,N",
    [
        (1, _KEY_SHARD_VOCABS["kimi_k3_tp8"]),
        (4, _KEY_SHARD_VOCABS["kimi_k3_tp2"]),
        (48, _KEY_SHARD_VOCABS["kimi_k3_tp8"]),
        (288, _KEY_SHARD_VOCABS["kimi_k3_tp8"]),
    ],
    ids=["fixed_split_block", "fixed_split_count", "split_48_rows", "row_per_program"],
)
def test_vocab_parallel_argmax_keys_dispatch_one_launch_and_graph_calls(M, N):
    """The family op selects the Gluon key launch, which keys a shard in one
    argmax launch without the packing launch, eagerly and under graph replay."""
    from tokenspeed_kernel.ops.sampling import vocab_parallel_argmax_keys
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    offset = 3 * N
    outputs = [torch.empty(M, device="cuda", dtype=torch.int64) for _ in range(3)]
    selected = select_kernel(
        "sampling",
        "vocab_parallel_argmax_keys",
        format_signature(logits=dense_tensor_format(x.dtype)),
    )
    assert selected.name == "gluon_vocab_parallel_argmax_keys_gfx950"
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        vocab_parallel_argmax_keys(x, vocab_offset=offset, out=outputs[0])
        with recorded_triton_launches() as launches:
            vocab_parallel_argmax_keys(x, vocab_offset=offset, out=outputs[0])
    stream.synchronize()
    argmax_kernels = {kernel.fn.__name__ for kernel in _gfx950_argmax_kernels()}
    assert len(launches) == 1 and launches[0] in argmax_kernels, launches
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for out in outputs:
            returned = vocab_parallel_argmax_keys(x, vocab_offset=offset, out=out)
            assert returned is out
    for _ in range(10):
        x.normal_()
        graph.replay()
        expected = _portable_keys(x, offset)
        for out in outputs:
            assert torch.equal(out, expected)


@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 warmup variants")
@pytest.mark.parametrize(
    "vocab", list(_KEY_SHARD_VOCABS.values()), ids=list(_KEY_SHARD_VOCABS)
)
def test_key_warmup_covers_every_row_tier_and_vocab_offset(vocab: int):
    """Warmup covers the key launch of every row tier, and the global
    vocabulary offset never compiles another binary.

    The key launch is its own binary of each kernel. The offset is a runtime
    argument kept out of Triton's integer specialization, so 0, 1, multiples
    of 16 and other offsets share the warmed binaries.
    """
    logits = torch.randn(256, vocab, device="cuda", dtype=torch.bfloat16)
    # Every shard width here is a multiple of 16.
    offsets = (0, 1, 2 * vocab, 2 * vocab + 5)
    expected = {offset: _portable_keys(logits, offset) for offset in offsets}

    def run(rows: int) -> None:
        for offset in offsets:
            out = torch.empty(rows, dtype=torch.int64, device="cuda")
            argmax_impl.launch_gluon_vocab_parallel_argmax_keys_gfx950(
                logits[:rows], vocab_offset=offset, out=out, warm_variants=False
            )
            assert torch.equal(out, expected[offset][:rows])

    assert_warmup_covers(
        _gfx950_argmax_kernels(),
        lambda: argmax_impl.launch_gluon_vocab_parallel_argmax_keys_gfx950(
            logits[:4],
            vocab_offset=vocab,
            out=torch.empty(4, dtype=torch.int64, device="cuda"),
            warm_variants=True,
        ),
        run,
        (1, 2, 4, 5, 32, 33, 64, 65, 128, 129, 256),
    )


@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 int64 row base")
@pytest.mark.parametrize(
    "M,N",
    [(3, 65536), (32, 4096), (129, 4096)],
    ids=["fixed_split_count", "fixed_split_block", "row_per_program"],
)
def test_argmax_row_offsets_past_int32(M: int, N: int):
    """Every kernel tier reads a last row that starts past 2^31 elements.

    The row starts past 2^31 elements (2^32 bytes) of its base. A strided
    view touches only the M rows.
    """
    stride = ((2**31 + 2**20) // (M - 1) + 63) // 64 * 64
    pool = torch.empty((M - 1) * stride + N, device="cuda", dtype=torch.bfloat16)
    logits = pool.as_strided((M, N), (stride, 1))
    assert (M - 1) * logits.stride(0) > 2**31
    torch.manual_seed(0xA950)
    logits.copy_(torch.randn(M, N, device="cuda", dtype=torch.bfloat16))
    rows = torch.arange(M, device="cuda")
    want = (rows * 977 + 13) % N
    logits[rows, want] = 100.0
    out = _argmax(logits, out=torch.empty(M, dtype=torch.int32, device="cuda"))
    torch.testing.assert_close(out.long(), want, atol=0, rtol=0)
