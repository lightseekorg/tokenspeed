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

"""Guard: no Qwen4-35B-A3B serving GEMM may reach hipBLASLt (``torch_mm``) on gfx950.

hipBLASLt is the performance bar and the oracle of the Gluon GEMMs, not a
serving path. ``gemm.mm`` runs the GEMV, decode and tile kernels through its
``mv`` branch and every other call through the registry's ``mm`` selection;
``torch_mm`` is that selection's last-resort solution, which calls ``F.linear``
and so hipBLASLt (Tensile ``Cijk_*``, or Torch's ``wvSpltK`` skinny kernels
below five rows).

``_GEMMS`` lists the BF16 weights the Qwen4-35B-A3B target, its MTP draft and
its vision tower send through ``mm`` (found by tracing served eager runs of both
checkpoints; see the GEMM README) with the row counts each sees: decode rows
(4 a request for the verify, 1 for the draft, up to 4 x 4 per request for the
draft's fc, whose activation reaches ``mm`` as 2-D ``[tokens * 4, K]``: see
``test_mtp_fc_hidden_reaches_the_gemm_registry_as_rows_of_streams``, since a 3-D
one skips the decode kernels), and prefill rows up to a 16384-token chunk (4 x
that for the fc).
Row ranges are tested whole: every row count up to 2048, and the counts
256 * t - 255 and 256 * t of every workgroup-round count t above it (the
large-M kernel's rule depends on ``ceil(M / 256)`` only).

Ranges that still select ``torch_mm`` are marked ``xfail(strict=True)``: closing
one turns the test into an unexpected pass, which fails until its mark is
removed here. A new Qwen4 serving shape or row range that falls to ``torch_mm``
fails without a mark.

The hyper-connection mix runs its own split-K kernels up to 256 rows; past
that its down projection goes through ``mm`` (``residual/gluon.py``), so its
weights are in the table and a profile of the mix's launches is checked for
Tensile kernels as well.
"""

from __future__ import annotations

import functools

import pytest
import torch
from torch.profiler import ProfilerActivity, profile
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops import gemm as gemm_ops  # noqa: E402
from tokenspeed_kernel.ops.residual import (  # noqa: E402
    gated_residual_mix,
    pad_gated_residual_projection_weight,
)

# name -> (N, K, row segments). The segments tile 1..the most rows served; a
# trailing "!" marks a range that still selects torch_mm (the open work).
_GEMMS: dict[str, tuple[int, int, str]] = {
    "lm_head": (248320, 2048, "1-64 65-72! 73-128 129-144! 145-256"),
    "gdn_in_proj": (
        12352,
        2048,
        "1-256 257-341! 342-640 641-1024! 1025-1280 1281-2048! 2049-2560 2561-3072! 3073-3840 3841-4096! 4097-16384",
    ),
    "attn_o_proj": (2048, 4096, "1-1024 1025-6144! 6145-8192 8193-12544! 12545-16384"),
    "attn_qkv": (
        9216,
        2048,
        "1-441 442-512! 513-896 897-1280! 1281-1792 1793-2560! 2561-3584 3585-4096! 4097-16384",
    ),
    "ple_kv": (10240, 2048, "1-377 378-512! 513-768 769-16384!"),
    "mtp_fc": (2048, 2048, "1-1024 1025-65536!"),
    "qsa_indexer": (640, 2048, "1-1152 1153-1216! 1217-1665 1666-16384!"),
    "moe_router": (256, 2048, "1-1280 1281-16384!"),
    "mtp_shared_gate_up": (1024, 2048, "1-64"),
    "mtp_shared_down": (2048, 512, "1-64"),
    # Hyper-connection down|inject (256 + 4 rows padded to 264) and the final
    # mixer's down projection; rows up to 256 never reach mm (the mix's own
    # split-K kernels serve them).
    "hc_down_inject": (264, 8192, "1-6143! 6144-8192 8193-16384!"),
    "hc_down_final": (256, 8192, "1-16384!"),
    "vision_qkv": (3456, 1152, "1-16384!"),
    "vision_proj": (1152, 1152, "1-16384!"),
    "vision_mlp_up": (4304, 1152, "1-16384!"),
    "vision_mlp_down": (1152, 4304, "1-16384!"),
    "vision_merger_fc1": (4608, 4608, "1-16384!"),
    "vision_merger_fc2": (2048, 4608, "1-16384!"),
}


def _parse_segments(text: str) -> tuple[tuple[int, int, bool], ...]:
    segments = []
    for token in text.split():
        on_hipblaslt = token.endswith("!")
        lo, _, hi = token.rstrip("!").partition("-")
        segments.append((int(lo), int(hi or lo), on_hipblaslt))
    return tuple(segments)


_SEGMENTS = {name: _parse_segments(text) for name, (_, _, text) in _GEMMS.items()}

# Why each weight's marked ranges are still on hipBLASLt (the open work).
_OPEN_WORK = {
    "lm_head": "65-72 rows: the quadrant GEMM ties hipBLASLt (1.01x) but its 128-row tile is under 9/16 full; 129-144 rows: a 256-row tile half empty, 1.04-1.05x slower (the 8-wave and persistent ping-pong designs are slower still; see the ops README)",
    "gdn_in_proj": "rows outside the quadrant GEMM's one-round rule (half tiles filling >= 3/4 of the CUs, row tiles > 2/3 full: 342-640) and the large-M kernel's CU rule: hipBLASLt wins or ties every Gluon tile measured (wave quantization: 1.125-2.25 rounds; stream-K's 256 KB partials cost more than they save)",
    "attn_o_proj": "prefill rows outside the large-M kernel's CU-utilization rule (1025-6144, 8193-12544): direct is 1.0-1.5x hipBLASLt and the 256 x 256 tiles leave CUs idle (rounds of 8 tiles a row tile); the 8-wave tile family of the ops README (128/256 halves) wins only at some rows (1024-1280) and stream-K loses",
    "attn_qkv": "rows outside the direct GEMM's range, the quadrant GEMM's one-round rule (513-896) and the large-M kernel's CU rule: hipBLASLt wins or ties every Gluon tile measured (wave quantization)",
    "ple_kv": "rows outside the quadrant GEMM's one-round rule (513-768): hipBLASLt is 7-13% faster than direct up to 1024 and the 256 x 256 tiles tie it only from 4096 rows (wave quantization)",
    "mtp_fc": "the draft's four residual streams in prefill (rows of 4 x tokens): direct loses from 1280 rows, the large-M kernel ties hipBLASLt within 1-7%",
    "qsa_indexer": "prefill rows 1153-1216 and above 1665: hipBLASLt wins or ties (direct 1.07-1.23x)",
    "moe_router": "prefill rows above 1280: hipBLASLt wins or ties (direct 1.05-1.34x)",
    "hc_down_inject": "the narrow split-K GEMM wins only where its row tiles times four K chunks fill the CUs in one round (6144-8192 rows); hipBLASLt is faster below and from 9216 rows",
    "hc_down_final": "the narrow split-K GEMM loses to hipBLASLt's 256-column tiles, which need no split-K reduction at N = 256 (76.6 vs 60.6 us at 8192 rows)",
    "vision_qkv": "the vision tower's GEMMs carry a bias epilogue and the large-M kernel is 1.0-4x slower at 576-4608 rows",
    "vision_proj": "the vision tower's GEMMs carry a bias epilogue and the large-M kernel is 1.0-4x slower at 576-4608 rows",
    "vision_mlp_up": "the vision tower's GEMMs carry a bias epilogue and the large-M kernel is 1.0-4x slower at 576-4608 rows",
    "vision_mlp_down": "the vision tower's GEMMs carry a bias epilogue and the large-M kernel is 1.0-4x slower at 576-4608 rows",
    "vision_merger_fc1": "the vision tower's GEMMs carry a bias epilogue and the large-M kernel is 1.0-4x slower at 576-4608 rows",
    "vision_merger_fc2": "the vision tower's GEMMs carry a bias epilogue and the large-M kernel is 1.0-4x slower at 576-4608 rows",
}


def _rows(lo: int, hi: int) -> list[int]:
    rows = set(range(lo, min(hi, 2048) + 1))
    for tile in range(-(-max(lo, 2049) // 256), -(-hi // 256) + 1):
        rows.update(r for r in (256 * tile - 255, 256 * tile) if lo <= r <= hi)
    rows.update((lo, hi))
    return sorted(rows)


def _cases():
    for name, (n, k, _) in _GEMMS.items():
        for lo, hi, on_hipblaslt in _SEGMENTS[name]:
            marks = (
                [
                    pytest.mark.xfail(
                        strict=True,
                        reason=f"hipBLASLt still serves {name} rows {lo}-{hi}: {_OPEN_WORK[name]}",
                    )
                ]
                if on_hipblaslt
                else []
            )
            yield pytest.param(name, n, k, lo, hi, marks=marks, id=f"{name}-{lo}-{hi}")


@functools.lru_cache(maxsize=None)
def _activations(k: int) -> torch.Tensor:
    """One activation buffer per K, sliced to each row count (aligned, contiguous)."""
    rows = max(_SEGMENTS[name][-1][1] for name, (_, kk, _) in _GEMMS.items() if kk == k)
    return torch.empty((rows, k), dtype=torch.bfloat16, device="cuda")


@functools.lru_cache(maxsize=None)
def _weight(n: int, k: int) -> torch.Tensor:
    return torch.empty((n, k), dtype=torch.bfloat16, device="cuda")


def _selected_kernel(x: torch.Tensor, weight: torch.Tensor) -> str:
    """The kernel ``gemm.mm`` selects for ``x @ weight.T`` (no bias, no out)."""
    m, k = x.shape
    n = weight.shape[0]
    if gemm_ops._use_mv(x, weight, None):
        operands_aligned, out_aligned = gemm_ops._mv_alignment(x, weight, None)
        return gemm_ops._select_mv(
            m, n, k, True, x.dtype, weight.dtype, False, operands_aligned, out_aligned
        ).__name__
    name = gemm_ops._mm_selected_kernel_name(
        x,
        weight,
        A_scales=None,
        B_scales=None,
        out_dtype=torch.bfloat16,
        quant=None,
        features=None,
    )
    assert name is not None, f"no kernel serves {m} x {n} x {k}"
    return name


@pytest.mark.parametrize("name,n,k,lo,hi", list(_cases()))
def test_qwen4_serving_gemm_avoids_hipblaslt(
    name: str, n: int, k: int, lo: int, hi: int
):
    weight, pool = _weight(n, k), _activations(k)
    on_torch = [
        m for m in _rows(lo, hi) if _selected_kernel(pool[:m], weight) == "torch_mm"
    ]
    assert not on_torch, f"{name} ({n} x {k}) rows {on_torch[:12]} select torch_mm"


def test_segments_tile_every_served_row_count():
    for name, segments in _SEGMENTS.items():
        assert segments[0][0] == 1, name
        for (_, hi, _), (lo, _, _) in zip(segments, segments[1:]):
            assert lo == hi + 1, name


def _launched_tensile_kernels(run) -> list[str]:
    run()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    return sorted(
        {
            event.name
            for event in prof.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
            and event.name.startswith("Cijk_")
        }
    )


_HC_STILL_HIPBLASLT = (
    "past 256 rows the mix's down projection goes through mm, which keeps "
    "hipBLASLt outside the narrow split-K GEMM's 6144-8192 rows of the "
    "264-row projection (see hc_down_inject / hc_down_final above)"
)


def _hc_cases():
    for lowrank_rows, kind in (((256, 260), "mix_inject"), ((256, 256), "mix_only")):
        for rows in (1, 64, 256, 257, 1024, 8192):
            served = rows <= 256 or (kind == "mix_inject" and 6144 <= rows <= 8192)
            marks = (
                []
                if served
                else [pytest.mark.xfail(strict=True, reason=_HC_STILL_HIPBLASLT)]
            )
            yield pytest.param(rows, lowrank_rows, marks=marks, id=f"{rows}-{kind}")


@pytest.mark.parametrize("rows,lowrank_rows", list(_hc_cases()))
def test_hyperconnection_mix_launches_no_hipblaslt_kernel(rows: int, lowrank_rows):
    hc_count, hidden_size = 4, 2048
    lowrank, projection_rows = lowrank_rows
    generator = torch.Generator(device="cuda").manual_seed(0)
    wide = hc_count * hidden_size
    normalized = torch.randn(
        (rows, wide), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    projection = 0.02 * torch.randn(
        (projection_rows, wide),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    projection = pad_gated_residual_projection_weight(
        projection, projection_rows=projection_rows
    )
    up = 0.02 * torch.randn(
        (wide, lowrank), dtype=torch.bfloat16, device="cuda", generator=generator
    )

    def run():
        return gated_residual_mix(
            normalized,
            projection,
            up,
            hc_count,
            hidden_size,
            lowrank,
            projection_rows=projection_rows,
            weights_independent=True,
        )

    assert _launched_tensile_kernels(run) == []
