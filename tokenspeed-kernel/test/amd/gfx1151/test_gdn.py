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

from itertools import accumulate

import pytest
import torch
from tokenspeed_kernel.ops.attention._signature import attention_format_signature
from tokenspeed_kernel.ops.attention.gdn import _chunk_prefill_traits, gdn_chunk_prefill
from tokenspeed_kernel.ops.attention.gdn._triton.index import (
    clear_chunk_plan_cache,
    set_total_chunks_hint,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.selection import select_kernel
from utils import (
    assert_warmup_covers,
    launched_constexpr,
    recorded_kernel_launches,
    recorded_triton_launches,
)

_RDNA35 = current_platform().is_amd and current_platform().arch_version == ArchVersion(
    11, 5
)
_NAME = "gluon_gdn_chunk_prefill_gfx1151"
_STAGES = ["norm", "cumsum", "kkt", "diagonal", "inverse", "wy", "state"]
_NAMES = {f"gluon_gdn_chunk_prefill_{role}_gfx1151" for role in _STAGES} | {_NAME}
_gpu = pytest.mark.skipif(not _RDNA35, reason="requires RDNA 3.5")


def _inputs(lengths, *, heads=(16, 32), dtype=torch.float32, index_dtype=torch.int32):
    gen = torch.Generator(device="cuda").manual_seed(593)
    rows = sum(lengths)
    hq, hv = heads

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    q, k = (rand(1, rows, hq, 128).bfloat16() for _ in range(2))
    v = rand(1, rows, hv, 128).bfloat16()
    g = torch.nn.functional.logsigmoid(rand(1, rows, hv) + 5)
    beta = rand(1, rows, hv).to(dtype).sigmoid()
    state = rand(len(lengths), hv, 128, 128).to(dtype)
    cu = torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=index_dtype)
    return q, k, v, g, beta, state, cu


def _run(data, *, solution=None, override=None, norm=True, final=True):
    q, k, v, g, beta, state, cu = data
    return gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=state,
        cu_seqlens=cu,
        num_householder=1,
        decay_lower_bound=None,
        qk_l2norm=norm,
        output_final_state=final,
        solution=solution,
        override=override,
    )


def _equal(got, expected):
    torch.testing.assert_close(got.out, expected.out, atol=0, rtol=0)
    torch.testing.assert_close(got.final_state, expected.final_state, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform().is_amd, reason="AMD GDN selection")
@pytest.mark.parametrize(
    "case",
    ["eligible", "fp16", "head", "value", "checkpoints", "output_h", "gdp", "clamp"],
)
def test_prefill_selection(case):
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    x = torch.empty(0, device="meta", dtype=dtype)
    sig = attention_format_signature(q=x, k=x, v=x)
    traits = _chunk_prefill_traits(
        64 if case == "head" else 128,
        64 if case == "value" else 128,
        16,
        32,
        case == "output_h",
        True,
        case == "checkpoints",
        2 if case == "gdp" else 1,
        -4.0 if case == "clamp" else None,
    )

    def choose(solution=None):
        return select_kernel(
            "attention", "gdn_chunk_prefill", sig, traits=traits, solution=solution
        ).name

    assert (choose() == _NAME) == (_RDNA35 and case == "eligible")
    assert choose("triton") == "triton_gdn_chunk_prefill"


@_gpu
@pytest.mark.parametrize(
    "lengths", [[1], [5, 0], [16], [17], [32], [33], [63, 64, 0, 65, 255, 65], [2048]]
)
@pytest.mark.parametrize("norm", [True, False])
def test_prefill_matches_portable(lengths, norm):
    data = _inputs(lengths, dtype=torch.float32 if norm else torch.bfloat16)
    if not norm:
        q, k = (
            torch.nn.functional.normalize(x.float(), dim=-1).bfloat16()
            for x in data[:2]
        )
        data = (q, k, *data[2:])
    expected = _run(data, solution="triton", norm=norm)
    with recorded_triton_launches() as launches:
        actual = _run(data, norm=norm)
    assert set(launches) == (
        _NAMES if norm else _NAMES - {"gluon_gdn_chunk_prefill_norm_gfx1151"}
    )
    _equal(actual, expected)
    assert actual.final_state.dtype == torch.float32


@_gpu
@pytest.mark.parametrize("heads", [(1, 1), (2, 8), (16, 48)])
def test_strided_prefill(heads):
    q, k, v, g, b, s, cu = _inputs(
        [19, 0, 172, 15], heads=heads, index_dtype=torch.int64
    )
    q = torch.stack([q, q], dim=-1)[..., 0]
    v = torch.stack([v, v], dim=2)[:, :, 0]
    data = (
        q,
        k.unsqueeze(-2),
        v.unsqueeze(-2),
        g,
        b.unsqueeze(-1),
        s.transpose(-1, -2),
        cu,
    )
    expected = _run(data, solution="triton", final=False)
    actual = _run(data, override=_NAME, final=False)
    assert actual.final_state is None
    _equal(actual, expected)


@_gpu
def test_prefill_skips_unrequested_final_state():
    from tokenspeed_kernel_amd.ops.gfx1151 import gdn

    data = _inputs([65, 0, 3], heads=(2, 4), dtype=torch.bfloat16)
    kernel = gdn.gluon_gdn_chunk_prefill_state_gfx1151
    with recorded_kernel_launches(kernel) as (launches,):
        actual = _run(data, final=False)
    _equal(actual, _run(data, solution="triton", final=False))
    # The wrapper could discard the result after the kernel already wrote it.
    (launch,) = launches
    assert launched_constexpr(kernel, launch, "Final") is None


@_gpu
def test_prefill_launcher_rejects_wrong_geometry():
    from tokenspeed_kernel_amd.ops.gfx1151.gdn import (
        launch_gluon_gdn_chunk_prefill_gfx1151,
    )

    q, k, v, g, beta, state, cu = _inputs([1], heads=(1, 2))
    plan = cu.new_zeros((1, 2))

    def launch(q, k, v, chunks):
        launch_gluon_gdn_chunk_prefill_gfx1151(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            cu_seqlens=cu,
            chunks=chunks,
            subchunks=plan,
            offsets=cu,
            scale=1.0,
            qk_l2norm=True,
            output_final_state=True,
        )

    with pytest.raises(ValueError, match="128-wide"):
        launch(q[..., :64], k[..., :64], v, plan)
    with pytest.raises(ValueError, match="128-wide"):
        launch(q, k, v[..., :64], plan)
    with pytest.raises(ValueError, match="chunk plans"):
        launch(q, k, v, plan[:, :1])


@_gpu
@pytest.mark.parametrize("final", [True, False])
def test_prefill_replay_rewrites_chunk_plan(final):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lens = [65, 65, 65, 61]
        data = _inputs(lens)
        cu = data[-1]
        try:
            _run(data, final=final)
            graph = torch.cuda.CUDAGraph()
            clear_chunk_plan_cache()
            set_total_chunks_hint(lens, cu)
            with torch.cuda.graph(graph, stream=stream):
                got = _run(data, final=final)
            for lengths in ([64, 64, 128, 0], [128, 64, 0, 64], [1, 127, 128, 0], lens):
                cu.copy_(
                    torch.tensor(
                        [0, *accumulate(lengths)], device="cuda", dtype=cu.dtype
                    )
                )
                data[2].normal_()
                data[5].normal_()
                graph.replay()
                clear_chunk_plan_cache()
                _equal(got, _run(data, solution="triton", final=final))
        finally:
            clear_chunk_plan_cache()


@_gpu
@pytest.mark.parametrize("final", [True, False])
def test_prefill_warmup_covers_lengths(final):
    from tokenspeed_kernel_amd.ops.gfx1151 import gdn

    def run(lengths):
        return _run(_inputs(lengths), final=final)

    assert_warmup_covers(
        [getattr(gdn, name) for name in _NAMES],
        lambda: run([128]),
        run,
        ([1], [3, 0, 11], [16], [17], [31, 0, 33], [64, 65, 99], [512]),
    )


@_gpu
def test_prefill_large_state_offset():
    from tokenspeed_kernel_amd.ops.gfx1151.gdn import (
        gluon_gdn_chunk_prefill_state_gfx1151,
    )

    # Simulate one request at the tail of a packed batch. Materialize only
    # the last chunk, whose first K/V state element starts past 2**31.
    last = 2**31 // (128 * 128) + 1
    h = torch.empty(1, last + 1, 1, 128, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, 1, 1, 128, device="cuda", dtype=h.dtype)
    v = torch.ones_like(k)
    g = torch.zeros(1, 1, 1, device="cuda")
    state = torch.full((1, 1, 128, 128), 3.0, device="cuda")
    resid = torch.empty_like(k)
    final = torch.empty_like(state)
    cu = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    offsets = torch.tensor([last, last + 1], device="cuda", dtype=torch.int64)
    gluon_gdn_chunk_prefill_state_gfx1151[(4,)](
        k,
        k,
        v,
        g,
        state,
        h,
        resid,
        final,
        cu,
        offsets,
        1,
        1,
        num_warps=8,
        num_stages=1,
    )
    torch.testing.assert_close(h[:, last], state.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(final, state, rtol=0, atol=0)
    torch.testing.assert_close(resid, v, rtol=0, atol=0)


@_gpu
def test_empty_prefill_preserves_state():
    data = _inputs([0, 0], dtype=torch.bfloat16)
    result = _run(data)
    assert result.out.shape == data[2].shape
    torch.testing.assert_close(result.final_state, data[5].float(), atol=0, rtol=0)
    assert _run(data, final=False).final_state is None


def _release_resume():
    import gc

    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        small = _inputs([17, 0])
        large = _inputs([511, 65])
    saved = [(x, x.data_ptr(), x.cpu()) for x in (*small, *large)]
    for data in (small, large, small):
        ref = _run(data, solution="triton")
        values = (ref.out.cpu(), ref.final_state.cpu())
        del ref
        with recorded_triton_launches() as launches:
            actual = _run(data)
        assert _NAME in launches
        torch.testing.assert_close(actual.out.cpu(), values[0], rtol=0, atol=0)
        torch.testing.assert_close(actual.final_state.cpu(), values[1], rtol=0, atol=0)
        del actual
        clear_chunk_plan_cache()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert not any(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        saver.resume(tag="weights")
        for tensor, address, expected in saved:
            assert tensor.data_ptr() == address
            torch.testing.assert_close(tensor.cpu(), expected, rtol=0, atol=0)
        actual = _run(data)
        torch.testing.assert_close(actual.out.cpu(), values[0], rtol=0, atol=0)
        torch.testing.assert_close(actual.final_state.cpu(), values[1], rtol=0, atol=0)
        del actual


@_gpu
def test_prefill_release_resume():
    import subprocess
    import sys
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    path = Path(__file__).resolve()
    source = (
        "import runpy, sys; "
        f"sys.path.insert(0, {str(path.parents[2])!r}); "
        f"runpy.run_path({str(path)!r})['_release_resume']()"
    )
    with memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=300)


@_gpu
@pytest.mark.parametrize("lengths", [[16], [17], [512], [129, 0, 130, 253]])
def test_bf16_beta_with_fp32_state(lengths):
    q, k, v, g, beta, state, cu = _inputs(lengths)
    data = (q, k, v, g, beta.bfloat16(), state, cu)
    actual = _run(data, norm=True)
    expected = _run(data, solution="triton", norm=True)
    _equal(actual, expected)
    # Reuse the returned state as the input to the next prefill.
    follow = (q, k, v, g, beta.bfloat16(), actual.final_state, cu)
    _equal(_run(follow, norm=True), _run(follow, solution="triton", norm=True))
