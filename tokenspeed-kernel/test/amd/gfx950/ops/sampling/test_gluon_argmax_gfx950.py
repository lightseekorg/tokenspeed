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

import pytest
import torch
from utils import is_cdna4, is_cdna5

MODEL_VOCABS = {
    "dsv4": 129280,  # V4 Pro/Flash and V4.1 Flash share the output vocabulary.
    "kimi_k3": 163840,
    "glm_5_3_flash": 154880,
}

if is_cdna4():
    from tokenspeed_kernel_amd.ops.gfx950.sampling import argmax as argmax_impl

    _ARCH = "gfx950"
    _argmax = argmax_impl.launch_gluon_argmax_gfx950
elif is_cdna5():
    from tokenspeed_kernel_amd.ops.gfx1250.sampling import argmax as argmax_impl

    _ARCH = "gfx1250"
    _argmax = argmax_impl.launch_gluon_argmax_gfx1250
else:
    pytest.skip(
        "AMD CDNA4 or CDNA5 is required for Gluon argmax tests",
        allow_module_level=True,
    )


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


@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 streams tiles per thread")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_argmax_ties_and_infinities_along_one_thread(dtype):
    """A thread keeps the best of the columns it loads, one tile after the
    other: an equal value a tile later must not replace the first one, a
    larger one must, -inf is a number, and NaNs before or after it are not."""
    tile = argmax_impl._TILE
    N = MODEL_VOCABS["dsv4"]
    x = torch.full((6, N), -5.0, device="cuda", dtype=dtype)
    x[0, 3 + tile] = 2.0
    x[0, 3 + 2 * tile] = 2.0
    x[1, 9] = 1.0
    x[1, 9 + tile] = 4.0
    x[2].fill_(float("nan"))
    x[2, 11 + tile] = -float("inf")
    x[2, 11 + 3 * tile] = -float("inf")
    x[3].fill_(-float("inf"))
    x[3, 0] = float("nan")
    x[4, N - 1] = 7.0
    x[4, N - 1 - tile] = 7.0
    x[5, 5 * tile] = float("nan")
    x[5, 5 * tile + 1] = -4.0
    expected = [3 + tile, 9 + tile, 11 + tile, 1, N - 1 - tile, 5 * tile + 1]
    for rows in (6, 40, 70):
        out = _argmax(x.repeat(rows // 6 + 1, 1)[:rows], out=None)
        assert out.tolist() == (expected * (rows // 6 + 1))[:rows]


# Both row counts run the split launch and the reduce launch from scratch.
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


def test_argmax_concurrent_streams_do_not_disturb_each_other():
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    xs = [torch.randn(4, MODEL_VOCABS["dsv4"], device="cuda") for _ in streams]
    outputs = [torch.empty(4, dtype=torch.int64, device="cuda") for _ in streams]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for _ in range(20):
        for stream, x, out in zip(streams, xs, outputs):
            with torch.cuda.stream(stream):
                _argmax(x, out=out)
    for stream in streams:
        stream.synchronize()
    for x, out in zip(xs, outputs):
        torch.testing.assert_close(out, torch.argmax(x, dim=-1), atol=0, rtol=0)


# The partial results are temporaries of a call: eager calls of every split
# tier, row counts not seen before and a captured graph leave nothing
# allocated once the caller's tensors and the graph are gone.
@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 keeps no scratch")
def test_argmax_keeps_no_memory_between_calls():
    vocab = MODEL_VOCABS["dsv4"]
    x = torch.randn(300, vocab, device="cuda", dtype=torch.bfloat16)
    expected = torch.argmax(x, dim=-1)
    # Compile every tier before measuring.
    for rows in (1, 40, 300):
        _argmax(x[:rows], out=None)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    for rows in (1, 7, 32, 33, 64, 65, 129, 300):
        out = _argmax(x[:rows], out=None)
        torch.testing.assert_close(out, expected[:rows], atol=0, rtol=0)
        del out
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.current_stream())
        out = _argmax(x[:9], out=None)
    stream.synchronize()
    torch.testing.assert_close(out, expected[:9], atol=0, rtol=0)
    del out
    assert torch.cuda.memory_allocated() == allocated
    graph = torch.cuda.CUDAGraph()
    captured = torch.empty(48, dtype=torch.int32, device="cuda")
    with torch.cuda.graph(graph):
        _argmax(x[:48], out=captured)
    graph.replay()
    torch.testing.assert_close(captured.long(), expected[:48], atol=0, rtol=0)
    del graph, captured
    assert torch.cuda.memory_allocated() == allocated


# Rows whose element offset from the first row exceeds 2**31: widely spaced
# rows of a pool that is mostly never touched. One split (stored index) and
# several splits (partial results).
@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 row offsets")
@pytest.mark.parametrize("N", [8192, 40000])
def test_argmax_rows_past_int32_element_offsets(N):
    rows, stride = 6, 2**29 + 64
    needed = rows * stride * 2 + 2**30
    if torch.cuda.mem_get_info()[0] < needed:
        pytest.skip(f"rows past 2**31 elements need {needed / 2**30:.1f} GiB free")
    pool = torch.empty((rows, stride), dtype=torch.bfloat16, device="cuda")
    x = pool[:, :N]
    assert (rows - 1) * x.stride(0) + N > 2**31
    generator = torch.Generator(device="cuda").manual_seed(N)
    x.copy_(torch.randn((rows, N), device="cuda", generator=generator))
    # A tie in the last row, and its last column the largest of another.
    x[-1, 77] = x[-1, N - 5] = 30.0
    x[-2, N - 1] = 31.0
    out = _argmax(x, out=None)
    torch.testing.assert_close(out, torch.argmax(x.float(), dim=-1), atol=0, rtol=0)
    assert out[-1].item() == 77 and out[-2].item() == N - 1


# A row's loads take 32-bit byte offsets from the row's base: a row of 2 GiB
# is not launched and takes the torch fallback.
@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 load reach")
def test_argmax_falls_back_for_rows_past_the_load_reach():
    N = 2**30
    if torch.cuda.mem_get_info()[0] < 3 * N * 2:
        pytest.skip("a 2 GiB row and its reference need 6 GiB free")
    x = torch.zeros((1, N), dtype=torch.bfloat16, device="cuda")
    x[0, N - 3] = 1.0
    launches = []

    def record(*args, **kwargs):
        launches.append(kwargs["N"])

    argmax_impl.gluon_argmax_gfx950.add_pre_run_hook(record)
    try:
        out = _argmax(x, out=None)
    finally:
        argmax_impl.gluon_argmax_gfx950.pre_run_hooks.remove(record)
    assert not launches
    assert out.item() == N - 3


def _scratch_cache_keys_for(logits, stream):
    prefix = (logits.device.index, stream.cuda_stream, logits.shape[0])
    return [key for key in argmax_impl._scratch_cache if key[:3] == prefix]


@pytest.mark.skipif(_ARCH != "gfx1250", reason="gfx1250 caches atomic scratch")
def test_argmax_concurrent_streams_use_independent_scratch():
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    xs = [torch.randn(4, MODEL_VOCABS["dsv4"], device="cuda") for _ in streams]
    outputs = [torch.empty(4, dtype=torch.int64, device="cuda") for _ in streams]
    scratch_pointers = []
    for stream, x, out in zip(streams, xs, outputs):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _argmax(x, out=out)
        keys = _scratch_cache_keys_for(x, stream)
        assert keys
        scratch_pointers.append(
            {
                tensor.data_ptr()
                for key in keys
                for tensor in argmax_impl._scratch_cache[key]
            }
        )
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


@pytest.mark.skipif(_ARCH != "gfx1250", reason="gfx1250 caches atomic scratch")
def test_argmax_first_capture_does_not_cache_graph_pool_scratch():
    x = torch.randn(7, MODEL_VOCABS["dsv4"], device="cuda")
    out = torch.empty(7, dtype=torch.int64, device="cuda")
    # Compile on a different stream, leaving the capture stream's scratch cold.
    _argmax(x, out=out)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    for key in _scratch_cache_keys_for(x, stream):
        argmax_impl._scratch_cache.pop(key)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _argmax(x, out=out)
    assert not _scratch_cache_keys_for(x, stream)
    for _ in range(3):
        x.normal_()
        graph.replay()
        torch.testing.assert_close(out, torch.argmax(x, dim=-1), atol=0, rtol=0)
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.current_stream())
        _argmax(x, out=out)
    stream.synchronize()
    assert _scratch_cache_keys_for(x, stream)
    torch.testing.assert_close(out, torch.argmax(x, dim=-1), atol=0, rtol=0)


@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 warmup variants")
def test_warmup_covers_every_row_tier_and_output_dtype():
    """Startup warms one launch; the sampler then launches any row count with
    its int32 buffer or the default int64 output, each its own binary."""
    from utils import assert_warmup_covers

    vocab = MODEL_VOCABS["dsv4"]
    logits = torch.randn(256, vocab, device="cuda", dtype=torch.bfloat16)
    kernels = (
        argmax_impl.gluon_argmax_gfx950,
        argmax_impl.gluon_argmax_reduce_gfx950,
    )

    def run(rows: int) -> None:
        for out in (None, torch.empty(rows, dtype=torch.int32, device="cuda")):
            result = argmax_impl.launch_gluon_argmax_gfx950(logits[:rows], out=out)
            torch.testing.assert_close(
                result.long(), torch.argmax(logits[:rows], dim=-1), atol=0, rtol=0
            )

    assert_warmup_covers(
        kernels,
        lambda: argmax_impl.launch_gluon_argmax_gfx950(
            logits[:4],
            out=torch.empty(4, dtype=torch.int64, device="cuda"),
            warm_variants=True,
        ),
        run,
        (1, 2, 3, 4, 5, 8, 17, 32, 33, 48, 64, 65, 100, 128, 129, 256),
    )


@pytest.mark.skipif(_ARCH != "gfx950", reason="gfx950 warmup variants")
def test_warmup_row_tiers_cover_every_config():
    """``_SELECT_TIER_ROWS`` must hit every outcome of ``_select_config``."""
    for vocab in MODEL_VOCABS.values():
        warmed = {
            argmax_impl._select_config(rows, vocab)
            for rows in argmax_impl._SELECT_TIER_ROWS
        }
        reachable = {argmax_impl._select_config(rows, vocab) for rows in range(1, 1025)}
        assert reachable == warmed
