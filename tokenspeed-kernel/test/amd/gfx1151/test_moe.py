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

import gc
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.ops.moe._triton import fp8, mxfp4
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import ArchVersion, Platform, current_platform
from tokenspeed_kernel.selection import NoKernelFoundError, kernel_override
from utils import (
    assert_no_triton_compile,
    assert_warmup_covers,
    recorded_triton_launches,
)

requires_gfx1151 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_amd
    or current_platform().arch_version != ArchVersion(11, 5),
    reason="requires RDNA 3.5",
)


_PORTABLE = {
    "fp8": "triton_fp8_block_precomputed_moe_apply",
    "mxfp4": "triton_mxfp4_precomputed_moe_apply",
}


def _plan(fmt, **options):
    args = dict(
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode="precomputed_topk",
        hidden=256,
        ispp=256,
        num_experts=64,
        top_k=2,
        fp8_scale_block_shape=(128, 128) if fmt == "fp8" else None,
        internal_activation_dtype="input" if fmt == "fp8" else "mxfp4",
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=True,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    return moe_plan(fmt, **(args | options))


def _apply(plan, x, w, probs, ids):
    return moe_apply(plan, x, w, None, probs, ids, routing_staged=False)


@pytest.mark.parametrize("fmt", ["fp8", "mxfp4"])
def test_sparse_plan_selection(fmt, mi350_platform, monkeypatch):
    rdna = replace(
        mi350_platform, arch_version=ArchVersion(11, 5), sm_features=frozenset()
    )
    monkeypatch.setattr(Platform, "_instance", rdna)
    portable = _PORTABLE[fmt]
    sparse = f"gluon_{fmt}_moe_apply_gfx1151"
    assert _plan(fmt, solution="gluon")["apply_kernel_name"] == sparse
    for experts in (32, 512):
        assert _plan(fmt, num_experts=experts)["apply_kernel_name"] == sparse
    for experts in (None, 31, 513):
        assert _plan(fmt, num_experts=experts)["apply_kernel_name"] == portable
    assert _plan(fmt, solution="triton")["apply_kernel_name"] == portable
    with kernel_override("moe", "apply", portable):
        assert _plan(fmt)["apply_kernel_name"] == portable

    if fmt == "fp8":
        with kernel_override("moe", "apply", sparse):
            plan = _plan(fmt, internal_activation_dtype="fp8")
            with pytest.raises(ValueError, match="requires BF16 activations"):
                _apply(plan, torch.empty(0), torch.nn.Module(), None, None)
    else:
        for options in (
            {"input_dtype": torch.float16},
            {"internal_activation_dtype": "input"},
            {"activation": "situ"},
            {"ep_size": 2},
            {"requires_deferred_finalize": True},
        ):
            assert _plan(fmt, **options)["apply_kernel_name"] == portable
        with pytest.raises(ValueError, match="incomplete"):
            moe_process_weights(_plan(fmt), torch.nn.Module())

    monkeypatch.setattr(
        Platform, "_instance", replace(rdna, arch_version=ArchVersion(12, 0))
    )
    assert _plan(fmt)["apply_kernel_name"] == portable
    with pytest.raises(NoKernelFoundError):
        _plan(fmt, solution="gluon")
    # An exact override can bypass capability matching but must never launch.
    with kernel_override("moe", "apply", sparse):
        plan = _plan(fmt)
        with pytest.raises(ValueError, match="requires AMD gfx1151"):
            _apply(plan, torch.empty(0), torch.nn.Module(), None, None)


def _inputs(fmt, intermediate, *, hidden, experts=64):
    generator = torch.Generator(device="cuda").manual_seed(157)
    x = torch.randn(5, hidden, dtype=torch.bfloat16, device="cuda", generator=generator)
    w = torch.nn.Module()
    # Non-contiguous top-k, repeated slots, dropped slots and an all-invalid row.
    ids = torch.tensor(
        [[3, 3, -1, 63, 1], [3, 64, -1, 5, 13]], device="cuda", dtype=torch.int64
    ).t()
    probs = torch.rand(2, 5, device="cuda", generator=generator).t()
    for name, n, k in (("w13", 2 * intermediate, hidden), ("w2", hidden, intermediate)):
        if fmt == "fp8":
            weight = torch.randn(experts, n, k, device="cuda", generator=generator).to(
                torch.float8_e4m3fn
            )
            scales = (
                torch.rand(
                    experts, n // 128, k // 128, device="cuda", generator=generator
                )
                / 16
            )
            suffix = "scale_inv"
        else:
            weight = torch.randint(
                256,
                (experts, n, k // 2),
                device="cuda",
                dtype=torch.uint8,
                generator=generator,
            )
            scales = torch.randint(
                118,
                124,
                (experts, n, k // 32),
                device="cuda",
                dtype=torch.uint8,
                generator=generator,
            )
            suffix = "scale"
        w.register_buffer(f"{name}_weight", weight)
        w.register_buffer(f"{name}_weight_{suffix}", scales)

    return x, w, probs, ids


@requires_gfx1151
@pytest.mark.parametrize("fmt", ["fp8", "mxfp4"])
def test_launcher_rejects_invalid_operands(fmt):
    from tokenspeed_kernel_amd.ops.gfx1151 import moe as gfx

    x, w, probs, ids = _inputs(fmt, 128, hidden=128)
    w13, s13, w2, s2 = w.buffers()

    def launch(a, gate, scale, weights, routes):
        args = a, gate, scale, w2, s2, weights, routes
        if fmt == "mxfp4":
            return gfx.launch_gluon_mxfp4_moe_apply_gfx1151(*args)
        return gfx.launch_gluon_fp8_moe_apply_gfx1151(
            *args, 1.0, None, 0.0, warm_variants=False
        )

    with pytest.raises(ValueError, match="operands"):
        launch(x[:, :64].contiguous(), w13, s13, probs, ids)
    with pytest.raises(ValueError, match="weights or scales"):
        launch(x, w13, s13[:-1], probs, ids)
    with pytest.raises(ValueError, match="operands"):
        launch(x, w13, s13, probs[:, :0], ids[:, :0])
    with pytest.raises(ValueError, match="route count"):
        launch(x.repeat(410, 1), w13, s13, probs.repeat(410, 1), ids.repeat(410, 1))


def _case(fmt, intermediate):
    x, w, probs, ids = _inputs(fmt, intermediate, hidden=256)

    plan = _plan(fmt, ispp=intermediate)
    moe_process_weights(plan, w)

    def apply(t):
        return _apply(plan, x[:t], w, probs[:t], ids[:t])

    return apply, list(w.buffers())


@requires_gfx1151
@pytest.mark.parametrize(
    ("fmt", "intermediate"), [("fp8", 128), ("mxfp4", 192), ("mxfp4", 256)]
)
def test_route_tiles_match_grouped(fmt, intermediate):
    apply, _ = _case(fmt, intermediate)
    grouped = apply(5)
    assert torch.count_nonzero(grouped[2]) == 0
    assert torch.count_nonzero(grouped[0]) > 0
    for t in (1, 2, 3, 4):
        torch.testing.assert_close(apply(t), grouped[:t], atol=0, rtol=0)


@requires_gfx1151
@pytest.mark.parametrize("fmt", ["fp8", "mxfp4"])
def test_repeated_experts_and_invalid_int64_ids(fmt):
    x, w, probs, ids = _inputs(fmt, 256, hidden=256)
    plan = _plan(fmt)
    portable = _plan(fmt, solution="triton")
    moe_process_weights(plan, w)
    # One WMMA tile can contain duplicate experts from different rows.
    # Invalid 64-bit ids must not wrap onto a valid expert when narrowed.
    ids.fill_(17)
    ids[0, 0] = 2**32 + 17
    ids[1, 1] = 17 - 2**32
    reference_ids = torch.where(ids == 17, ids, -1)
    x, probs, ids, reference_ids = (
        a.repeat(410, 1) for a in (x, probs, ids, reference_ids)
    )
    for t in (2, 5, 2049):
        args = (x[:t], w, probs[:t])
        expected = _apply(portable, *args, reference_ids[:t])
        actual = _apply(plan, *args, ids[:t])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_gfx1151
@pytest.mark.parametrize("fmt", ["fp8", "mxfp4"])
def test_replay_multiple_windows(fmt):
    x, w, _, _ = _inputs(fmt, 128, hidden=128, experts=256)
    opts = dict(hidden=128, ispp=128, top_k=8, num_experts=256)
    plan = _plan(fmt, **opts)
    portable = _plan(fmt, solution="triton", **opts)
    moe_process_weights(plan, w)
    ids = torch.full((4, 8), 17, dtype=torch.int32, device="cuda")
    args = x[:4], w, torch.full_like(ids, 0.125, dtype=torch.float32), ids
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with recorded_triton_launches() as launches:
            eager = _apply(plan, *args)
        assert ("_allocate_tiles" in launches) == (fmt == "fp8")
        assert launches.count(f"gluon_{fmt}_moe_apply_gfx1151") == 2
        torch.testing.assert_close(eager, _apply(portable, *args), atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = _apply(plan, *args)
        # Repeated ids may straddle two windows. Drop and refill the latter.
        for expert in (-1, 255, 17):
            ids[2:].fill_(expert)
            graph.replay()
            torch.testing.assert_close(actual, _apply(portable, *args), atol=0, rtol=0)
    stream.synchronize()


@requires_gfx1151
@pytest.mark.parametrize(
    "fmt,intermediate,rows", [("mxfp4", 192, 4), ("fp8", 256, 4), ("fp8", 256, 70)]
)
def test_replay_dropped_routes(fmt, intermediate, rows):
    # MXFP4 clears five 192-column spans and a 64-column tail. FP8 masks
    # dropped rows in the combine, for both split and grouped projections.
    x, w, probs, ids = _inputs(fmt, intermediate, hidden=1024)
    plan = _plan(fmt, hidden=1024, ispp=intermediate)
    portable = _plan(fmt, hidden=1024, ispp=intermediate, solution="triton")
    moe_process_weights(plan, w)
    if rows > x.shape[0]:
        x, probs, ids = (a.repeat(14, 1) for a in (x, probs, ids))
    ids = ids[:rows]
    args = x[:rows], w, probs[:rows], ids
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ids.fill_(17)
        with recorded_triton_launches() as launches:
            _apply(plan, *args)
        assert launches.count(f"gluon_{fmt}_moe_apply_gfx1151") == 2
        if fmt == "mxfp4":
            assert "gluon_mxfp4_moe_quantize_gfx1151" in launches
        else:
            assert ("gluon_fp8_moe_reduce_gfx1151" in launches) == (rows == 4)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = _apply(plan, *args)
        for left, right in ((17, 3), (-1, 3), (17, 64), (-1, 64), (17, 3)):
            ids[:, 0].fill_(left)
            ids[:, 1].fill_(right)
            graph.replay()
            torch.testing.assert_close(output, _apply(portable, *args), atol=0, rtol=0)
    stream.synchronize()


@requires_gfx1151
def test_fp8_clamped_swiglu():
    x, w, probs, ids = _inputs("fp8", 256, hidden=256)
    w.swiglu_arg = SimpleNamespace(limit=0.75, alpha=1.375)
    w.swiglu_beta = 0.125
    opts = dict(activation="swiglu", swiglu_form="generalized", activation_clamped=True)
    plan = _plan("fp8", **opts)
    assert plan["apply_kernel_name"] == "gluon_fp8_moe_apply_gfx1151"
    portable = _plan("fp8", solution="triton", **opts)
    x, probs, ids = (a.repeat(14, 1) for a in (x, probs, ids))
    for t in (2, 8, 70):
        args = x[:t], w, probs[:t], ids[:t]
        torch.testing.assert_close(
            _apply(plan, *args), _apply(portable, *args), atol=0, rtol=0
        )


@requires_gfx1151
def test_mxfp4_rounding():
    from tokenspeed_kernel.numerics.torch.quantization import (
        dequantize_mxfp4,
        fake_quantize_mxfp4_even,
    )
    from tokenspeed_kernel_amd.ops.gfx1151.moe import gluon_mxfp4_moe_quantize_gfx1151

    # Keep a fixed peak of four in each 32-channel group. Include half-way
    # values and tiny products on both sides of the 32-bit shift boundary.
    row = [
        0.0,
        -0.0,
        0.25,
        0.75,
        1.25,
        1.75,
        2.5,
        3.5,
        4.0,
        2.0**-32,
        2.0**-33,
        2.0**-34,
        2.0**-64,
        2.0**-65,
        2.0**-66,
        2.0**-97,
    ]
    x = torch.tensor(
        row + [-v for v in row], device="cuda", dtype=torch.bfloat16
    ).repeat(4, 8)
    packed = torch.empty((4, 128), device=x.device, dtype=torch.uint8)
    scales = torch.empty((4, 8), device=x.device, dtype=torch.uint8)
    mxfp4._quantize_mxfp4_kernel[(1, 1)](x, packed, scales, 4, 256, 4, 256, num_warps=2)
    expected = dequantize_mxfp4(packed, scales).bfloat16()
    actual = torch.empty_like(x)
    gluon_mxfp4_moe_quantize_gfx1151[(1, 4)](
        x, actual, 256, False, 256, IDs=None, Out=None, E=0, H=0, num_warps=1
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Check the mathematical oracle independently of the portable kernel.
    # AMD's variable shift discards the upper bits at 32, 64 and 96. Preserve
    # the portable result for these inputs across direct and fallback paths.
    oracle = fake_quantize_mxfp4_even(x).bfloat16()
    wrapped = (x.abs() == 2.0**-33) | (x.abs() == 2.0**-65) | (x.abs() == 2.0**-97)
    assert torch.equal(actual != oracle, wrapped)
    torch.testing.assert_close(actual[wrapped], x[wrapped].sign() * 0.5, atol=0, rtol=0)


@requires_gfx1151
@pytest.mark.parametrize(
    ("fmt", "hidden", "intermediate", "repeat"),
    [
        ("fp8", 256, 256, 7),
        ("fp8", 384, 512, 15),
        ("mxfp4", 256, 192, 7),
        ("mxfp4", 256, 256, 7),
        ("mxfp4", 384, 512, 7),
        ("mxfp4", 768, 512, 7),
    ],
)
def test_grouped_replay(fmt, hidden, intermediate, repeat):
    # Cover multiple K tiles and different alignments for gate/up and down.
    x, w, probs, ids = _inputs(fmt, intermediate, hidden=hidden)
    x = x.repeat(repeat, 1)
    probs = probs.t().repeat(1, repeat).t()
    ids = ids.t().repeat(1, repeat).t()
    plan = _plan(fmt, hidden=hidden, ispp=intermediate)
    moe_process_weights(plan, w)

    def grouped():
        return _apply(plan, x, w, probs, ids)

    portable = _plan(fmt, hidden=hidden, ispp=intermediate, solution="triton")

    def reference():
        return _apply(portable, x, w, probs, ids)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Exercise both projections before capture, including a partial tile.
        with recorded_triton_launches() as launches:
            eager = grouped()
        assert launches.count(f"gluon_{fmt}_moe_apply_gfx1151") == 2
        assert "_allocate_tiles" in launches
        torch.testing.assert_close(eager, reference(), rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = grouped()
        # Fill all 64 experts, then concentrate every slot in one expert.
        spread = torch.arange(ids.numel(), device=ids.device).view_as(ids) % 64
        for routes in (spread, 63, -1, 64, spread):
            if isinstance(routes, torch.Tensor):
                ids.copy_(routes)
            else:
                ids.fill_(routes)
            graph.replay()
            torch.testing.assert_close(output, reference(), rtol=0, atol=0)
    stream.synchronize()


def _release_resume():
    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        cases = [_case("fp8", 256), _case("mxfp4", 192)]
    saved = [(w, w.data_ptr(), w.cpu()) for _, tensors in cases for w in tensors]
    for t in (1, 4, 5, 1):
        expected = [apply(t).cpu() for apply, _ in cases]
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume(tag="weights")
        for w, ptr, snapshot in saved:
            assert w.data_ptr() == ptr
            assert torch.equal(w.cpu().view(torch.uint8), snapshot.view(torch.uint8))
        for (apply, _), ref in zip(cases, expected, strict=True):
            torch.testing.assert_close(apply(t).cpu(), ref, rtol=0, atol=0)


@requires_gfx1151
def test_release_resume_route_tiles():
    memory_saver = pytest.importorskip("torch_memory_saver")
    path = Path(__file__).resolve()
    source = f"import runpy; runpy.run_path({str(path)!r})['_release_resume']()"
    with memory_saver.configure_subprocess():
        # The child runs outside pytest and does not inherit conftest's paths.
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(path.parents[2]),
                str(path.parents[3] / "python"),
                env.get("PYTHONPATH", ""),
            ]
        )
        subprocess.run([sys.executable, "-c", source], check=True, env=env, timeout=300)


@requires_gfx1151
@pytest.mark.parametrize("fmt", ["fp8", "mxfp4"])
@pytest.mark.parametrize(
    ("prefill", "top", "experts"), [(96, 2, 64), (2049, 2, 64), (96, 8, 256)]
)
def test_sparse_dispatch_and_specialization(fmt, prefill, top, experts):
    from tokenspeed_kernel_amd.ops.gfx1151 import moe as gfx

    x, w, probs, ids = _inputs(fmt, 256, hidden=256, experts=experts)
    repeats = (prefill + 4) // 5
    x = x.repeat(repeats, 1)
    probs, ids = (a.repeat(repeats, top // 2) for a in (probs, ids))
    plan = _plan(fmt, top_k=top, num_experts=experts)
    name = f"gluon_{fmt}_moe_apply_gfx1151"
    assert plan["apply_kernel_name"] == name
    portable = _plan(fmt, top_k=top, num_experts=experts, solution="triton")
    with recorded_triton_launches() as launches:
        reference = _apply(portable, x, w, probs, ids)
    assert name not in launches
    moe_process_weights(plan, w)

    def apply(t):
        return _apply(plan, x[:t], w, probs[:t], ids[:t])

    kernels = (
        (
            gfx._group_routes,
            gfx._allocate_tiles,
            gfx._combine_routes,
            gfx.gluon_fp8_moe_apply_gfx1151,
            gfx.gluon_fp8_moe_reduce_gfx1151,
        )
        if fmt == "fp8"
        else (
            gfx._group_routes,
            gfx._allocate_tiles,
            gfx._combine_routes,
            gfx.gluon_mxfp4_moe_apply_gfx1151,
            gfx.gluon_mxfp4_moe_quantize_gfx1151,
        )
    )

    # Eager startup sees a full prefill and a single decode request. Intermediate
    # rows must not cause the first grouped split-K compile during serving.
    def warm():
        with kernel_warmup(enabled=True):
            actual = apply(prefill)
            torch.testing.assert_close(actual, reference[:prefill], atol=0, rtol=0)
            apply(1)

    assert_warmup_covers(kernels, warm, apply, (2, 3, 4, 6, 8, 9, 64, 66, 72, 96))
    with assert_no_triton_compile(*kernels):
        for t in (2, 3, 4, 5, 6, 15, 17, 24, 32, 63, 64, 66, 88, 96):
            with recorded_triton_launches() as launches:
                result = apply(t)
            assert launches.count(name) == 2
            if fmt == "fp8":
                assert launches.count("gluon_fp8_moe_reduce_gfx1151") == (
                    2 if t * top <= 128 else 0
                )
            assert "_combine_routes" in launches
            grouped = t > 4 or (fmt == "fp8" and t * top > 16)
            assert ("_allocate_tiles" in launches) == grouped
            torch.testing.assert_close(result, reference[:t], atol=0, rtol=0)


@requires_gfx1151
@pytest.mark.parametrize("fmt", ["fp8", "mxfp4"])
def test_sparse_plan_portable_batches(fmt):
    x, w, probs, ids = _inputs(fmt, 256, hidden=256)
    x, probs, ids = (a.repeat(410, 1) for a in (x, probs, ids))
    plan = _plan(fmt)
    portable = _plan(fmt, solution="triton")
    moe_process_weights(plan, w)
    # 2049 top-2 rows exceed 64 routes per expert for a bank of 64.
    for t in (0, 1, 513, 2048, 2049):
        args = (x[:t], w, probs[:t], ids[:t])
        with recorded_triton_launches() as launches:
            expected = _apply(portable, *args)
        projection = f"gluon_{fmt}_moe_apply_gfx1151"
        assert projection not in launches
        with recorded_triton_launches() as launches:
            actual = _apply(plan, *args)
        assert (projection in launches) == (t in (1, 513, 2048))
        assert ("_allocate_tiles" in launches) == (t in (513, 2048))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_gfx1151
@pytest.mark.parametrize("fmt", ["fp8", "mxfp4"])
def test_last_expert_above_int32(fmt):
    # At expert 256 the first gate row starts at byte 2**31. Touch only
    # that expert, then compare to the portable path with the same slices.
    experts, intermediate = 257, 2048
    hidden = 2048 if fmt == "fp8" else 4096
    gen = torch.Generator(device="cuda").manual_seed(1234)
    w, last = torch.nn.Module(), torch.nn.Module()
    for key, n, k in (("w13", 2 * intermediate, hidden), ("w2", hidden, intermediate)):
        if fmt == "fp8":
            weight = torch.empty(
                (experts, n, k), device="cuda", dtype=torch.float8_e4m3fn
            )
            weight[-1].copy_(torch.randn((n, k), device="cuda", generator=gen))
            scale = torch.empty((experts, n // 128, k // 128), device="cuda")
            scale[-1].fill_(1 / 64)
            suffix = "scale_inv"
        else:
            weight = torch.empty((experts, n, k // 2), device="cuda", dtype=torch.uint8)
            weight[-1].random_(0, 256, generator=gen)
            scale = torch.empty((experts, n, k // 32), device="cuda", dtype=torch.uint8)
            scale[-1].fill_(120)
            suffix = "scale"
        for part, t in (("weight", weight), (f"weight_{suffix}", scale)):
            w.register_buffer(f"{key}_{part}", t)
            last.register_buffer(f"{key}_{part}", t[-1:])
    x = torch.randn((1, hidden), device="cuda", dtype=torch.bfloat16, generator=gen)
    probs = torch.ones((1, 1), device="cuda")
    ids = torch.full((1, 1), experts - 1, device="cuda", dtype=torch.int32)
    empty = torch.zeros_like(ids)
    plan = _plan(fmt, hidden=hidden, ispp=intermediate, num_experts=experts, top_k=1)
    if fmt == "fp8":
        reference = fp8._triton_fp8_moe_impl(x, last, probs, empty)
    else:
        reference = mxfp4._moe(plan, x, last, probs, empty, True)
    actual = _apply(plan, x, w, probs, ids)
    assert torch.count_nonzero(reference) > 0
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@requires_gfx1151
@pytest.mark.parametrize("sharded", [False, True])
def test_mxfp4_module_traits(sharded):
    # Optional plan arguments can leave the activation or EP degree unknown
    # until the layer supplies its weights. Both use the linear layout.
    x, w, probs, ids = _inputs("mxfp4", 256, hidden=256)
    if sharded:
        w.ep_size, w.ep_rank = 2, 1
        ids[0, 0] = 67
    else:
        w.activation = "situ"
        w.activation_situ_beta = 1.5
    options = dict(activation=None, num_experts=128 if sharded else 64)
    plan = _plan("mxfp4", **options)
    portable = _plan("mxfp4", solution="triton", **options)
    moe_process_weights(plan, w)
    with recorded_triton_launches() as launches:
        actual = _apply(plan, x, w, probs, ids)
    assert "gluon_mxfp4_moe_apply_gfx1151" not in launches
    assert torch.count_nonzero(actual[0]) > 0
    expected = _apply(portable, x, w, probs, ids)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
