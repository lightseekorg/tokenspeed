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

"""Startup warmup of FlashInfer's MXFP8 GEMM token buckets."""

import contextlib
import gc
import weakref

import pytest
import torch
from tokenspeed_kernel.ops import tuning
from tokenspeed_kernel.ops.gemm import flashinfer as fi
from tokenspeed_kernel.ops.tuning import (
    autotune,
    is_autotuning,
    kernel_warmup,
    set_autotune_max_num_tokens,
)

_BUCKETS = (1, 2, 4, 8, 128, 256, 384, 512)
_K, _N = 256, 128
_K_TILES = (_K + 127) // 128


class _Blocklist:
    """Minimal AutoTuner blocklist for ``tuning.autotune(tune_mode=True)``."""

    def __init__(self) -> None:
        self._invalid: dict[str, set[int]] = {}


class _Tuner:
    """FlashInfer's tuning-mode state, for hosts without FlashInfer."""

    def __init__(self) -> None:
        self.is_tuning_mode = False
        self._blocklist = _Blocklist()


class _AutotunerModule:
    """FlashInfer autotuner stand-in whose autotune(False) keeps the mode."""

    def __init__(self) -> None:
        self.tuner = _Tuner()
        outer = self

        class AutoTuner:
            """Stand-in AutoTuner exposing the hooks tokenspeed wraps."""

            def search_cache(self, *args, **kwargs):
                del args, kwargs
                return (False, 0, -1, None)

            def choose_one(self, *args, **kwargs):
                del args, kwargs
                return None

            @staticmethod
            def get() -> _Tuner:
                return outer.tuner

        self.AutoTuner = AutoTuner

    @contextlib.contextmanager
    def autotune(self, tune_mode, **kwargs):
        del kwargs
        if not tune_mode:
            yield
            return
        previous, self.tuner.is_tuning_mode = self.tuner.is_tuning_mode, True
        try:
            yield
        finally:
            self.tuner.is_tuning_mode = previous


def _operands(rows, n, device):
    """FP8 activations, column-major weight and swizzled unit scales."""
    a = torch.zeros((rows, _K), dtype=torch.float8_e4m3fn, device=device)
    a_scales = torch.full(
        ((rows + 127) // 128 * 128 * _K_TILES * 4,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    b = torch.zeros((n, _K), dtype=torch.float8_e4m3fn, device=device).t()
    b_scales = torch.full(
        ((n + 127) // 128 * 128 * _K_TILES * 4,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    return a, b, a_scales, b_scales


@pytest.fixture
def warmup_env(monkeypatch):
    """Record mm_mxfp8 launches over _BUCKETS with a 512-token ceiling."""
    calls = []

    def mm_mxfp8(a, b, a_scales, b_scales, *, out_dtype, backend):
        assert backend == "cute-dsl"
        storage = a if a._base is None else a._base
        calls.append(
            (a.shape[0], a_scales.numel(), weakref.ref(storage), is_autotuning())
        )
        return torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)

    if tuning._autotuner is None:
        monkeypatch.setattr(tuning, "_autotuner", _AutotunerModule())
    monkeypatch.setattr(fi, "mm_mxfp8", mm_mxfp8)
    monkeypatch.setattr(
        fi, "mxfp8_warmup_buckets", lambda rows: tuple(m for m in _BUCKETS if m <= rows)
    )
    monkeypatch.setattr(fi, "_warmed_mxfp8_shapes", set())
    previous = tuning.get_autotune_max_num_tokens()
    set_autotune_max_num_tokens(512)
    yield calls
    set_autotune_max_num_tokens(previous)


def test_warm_mxfp8_buckets_runs_every_other_bucket_once_untuned(warmup_env):
    """Kernel warmup runs each other bucket once, lookup-only, then releases.

    Outside kernel warmup nothing runs. Inside it, even under an enclosing
    tuning scope, every bucket except the encountered row count runs once
    with tuning off; buckets within A slice A, larger ones use scratch that is
    freed on return, and a warmed shape does not run again.
    """
    calls = warmup_env
    a, b, a_scales, b_scales = _operands(128, _N, "cpu")
    fi._warm_mxfp8_buckets(a, b, a_scales, b_scales, torch.bfloat16)
    assert calls == []

    with (
        autotune(tune_mode=True, tuning_buckets=None, round_up=None),
        kernel_warmup(enabled=True),
    ):
        fi._warm_mxfp8_buckets(a, b, a_scales, b_scales, torch.bfloat16)
        assert is_autotuning()
        fi._warm_mxfp8_buckets(a, b, a_scales, b_scales, torch.bfloat16)
    assert [rows for rows, *_ in calls] == [1, 2, 4, 8, 256, 384, 512]
    assert not any(tuned for *_, tuned in calls)
    gc.collect()
    for rows, scale_bytes, storage, _ in calls:
        assert scale_bytes == (rows + 127) // 128 * 128 * _K_TILES * 4
        # Rows within A read A itself; scratch for larger rows is released.
        assert (storage() is a) == (rows <= 128)


def test_warm_mxfp8_buckets_wide_activation_slices_every_bucket(warmup_env):
    """An activation covering the ceiling serves every other bucket itself."""
    calls = warmup_env
    a, b, a_scales, b_scales = _operands(512, 256, "cpu")
    with kernel_warmup(enabled=True):
        fi._warm_mxfp8_buckets(a, b, a_scales, b_scales, torch.bfloat16)
    assert [rows for rows, *_ in calls] == [1, 2, 4, 8, 128, 256, 384]
    assert all(storage() is a for _, _, storage, _ in calls)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_warm_mxfp8_buckets_leaves_ordinary_cuda_pool_unchanged(warmup_env):
    """Repeated warmups add no ordinary-pool CUDA segments or blocks."""

    def ordinary_pool():
        device = torch.cuda.current_device()
        segments = [
            segment
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == device
            and tuple(segment["segment_pool_id"]) == (0, 0)
        ]
        active = []
        for segment in segments:
            for block in segment["blocks"]:
                if block["state"] == "active_allocated":
                    active.append(block["size"])
        active.sort()
        return sum(segment["total_size"] for segment in segments), active

    operands = _operands(128, _N, "cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = ordinary_pool()
    for _ in range(3):
        fi._warmed_mxfp8_shapes.clear()
        with kernel_warmup(enabled=True):
            fi._warm_mxfp8_buckets(*operands, torch.bfloat16)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        assert ordinary_pool() == baseline
