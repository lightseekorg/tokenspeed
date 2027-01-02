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

"""Tests of the DeepSeek V4.1 attention core (att, atc).

The DeepSeek V4.1 attention core (att, atc) on a slice of the FFN plan,
against the regular selected_attention_rope.
"""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from monokernel_testing import words  # noqa: E402
from tokenspeed_kernel.ops.attention import dsv41  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import (  # noqa: E402
    core,
    layer,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41.dims import (  # noqa: E402
    Dims,
)

STEP = 11
LAYER = 3


def _arena(rows, fmt, pad):
    """Place ``rows`` in a padded paged cache.

    ``rows`` in a paged cache of format ``fmt`` whose pages are ``pad``
    bytes apart past their records (rows at slots ``0 ..``).
    """
    width = {"swa": 528, "global": 288}[fmt]
    pages = (rows.shape[0] + 63) // 64
    stride = 64 * width + pad
    raw = torch.zeros(pages * stride, dtype=torch.uint8, device="cuda")
    cache = raw.as_strided((pages, 64, width), (stride, width, 1))
    dsv41.cache_scatter(rows, cache, torch.arange(rows.shape[0], device="cuda"), fmt)
    return cache


# A global width of 0: a layer that attends only its window (the runtime's
# placeholder global operands: one page, no slots).
@pytest.mark.parametrize(
    "rows,world,glb_w",
    [
        (1, 4, 512),
        (6, 4, 512),
        (12, 4, 512),
        (24, 4, 512),
        (48, 4, 512),
        (6, 2, 512),
        (1, 4, 0),
        (6, 4, 0),
        (24, 4, 0),
    ],
)
def test_attention_core_matches_regular_kernels(rows, world, glb_w):
    g = torch.Generator().manual_seed(7 + rows)
    heads = core.local_heads(world)
    swa = _arena(torch.randn(512, 512, generator=g).bfloat16().cuda(), "swa", 512)
    glb = _arena(torch.randn(4096, 512, generator=g).bfloat16().cuda(), "global", 256)
    # Negative slots and slots past the cache read nothing.
    swa_slots = torch.randint(-2, 512, (rows, 128), generator=g).int().cuda()
    glb_slots = torch.randint(-1, 4200, (rows, 512), generator=g).int().cuda()
    swa_lens = torch.randint(0, 129, (rows,), generator=g)
    glb_lens = torch.randint(0, 513, (rows,), generator=g)
    swa_lens[:2] = 128
    glb_lens[:2] = 512
    if glb_w == 0:
        glb_lens.zero_()
    swa_lens, glb_lens = swa_lens.int().cuda(), glb_lens.int().cuda()
    q = torch.randn(rows, heads, 512, generator=g).bfloat16().cuda()
    sink = torch.linspace(-3, 3, heads).cuda()
    positions = torch.arange(rows, dtype=torch.int64, device="cuda") * 37 + 5
    angles = (
        torch.arange(4096 * 32, dtype=torch.float32, device="cuda").reshape(4096, 32)
        * 1e-3
    )
    cos_sin = torch.cat((angles.cos(), -angles.sin()), dim=1).contiguous()
    scale = 512**-0.5
    want = dsv41.selected_attention_rope(
        q,
        swa,
        swa_slots,
        swa_lens,
        glb,
        glb_slots,
        glb_lens,
        sink,
        scale,
        None,
        positions,
        cos_sin,
        None,
    )
    dims = Dims(hidden=5120, inter=2304 // world, world=world)
    plan = layer.ffn_plan(dims, rows, 1, False, True, (128, glb_w), False).only(
        ("att", "atc")
    )
    if glb_w == 0:
        glb = torch.zeros(1, 64, 288, dtype=torch.uint8, device="cuda")
        glb_slots = torch.empty(rows, 0, dtype=torch.int32, device="cuda")
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
    dummy = torch.zeros(1, device="cuda")
    layer.launch_gluon_deepseek_v41_ffn_gfx950(
        plan,
        scratch=scratch,
        step=torch.full((1,), STEP, dtype=torch.int32, device="cuda"),
        layer=LAYER,
        bases=torch.zeros(world, dtype=torch.int64, device="cuda"),
        parity=0,
        rank=0,
        seam_ops=(dummy,) * 12,
        norm_ops=(dummy,),
        router_ops=(dummy, dummy),
        shared_ops=(dummy,) * 4,
        expert_ops=(dummy,) * 5 + (0,) * 8,
        trace_buf=None,
        core_ops=(
            q,
            swa,
            swa.stride(0),
            swa.shape[0] * 64,
            swa_slots,
            swa_lens,
            glb,
            glb.stride(0),
            glb.shape[0] * 64,
            glb_slots,
            glb_lens,
            sink,
            positions,
            cos_sin,
            128,
            glb_w,
            scale,
        ),
    )
    torch.cuda.synchronize()
    xo = torch.stack(
        [words(scratch, plan, "xo", heads * 256, row=r) for r in range(rows)]
    )
    got = xo.contiguous().view(torch.bfloat16).view(rows, heads, 512)
    # The tiles' states merge in another order than the regular splits, and
    # the regular splits' partials are BF16.
    torch.testing.assert_close(got.float(), want.float(), rtol=0.008, atol=0.008)


@gluon.jit
def _cv_rows_kernel(
    cache,
    slots,
    length,
    values_out,
    scales_out,
    page_stride,
    capacity,
    fresh,
    SWA: gl.constexpr,
    FRESH: gl.constexpr,
):
    """Tile ``program_id`` of ``slots``' rows as a fronted launch's core
    loads them past the caches, raw: values, then scales (with ``FRESH``
    the rows flagged in ``fresh`` past the caches, as a KV source's)."""
    tile = gl.program_id(0)
    NW: gl.constexpr = gl.num_warps()
    if SWA:
        raw: gl.constexpr = gl.BlockedLayout(
            [1, 1, 16], [2, 32, 1], [NW, 1, 1], [2, 1, 0]
        )
        rows: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, raw))
    else:
        raw: gl.constexpr = gl.BlockedLayout(
            [1, 1, 2, 2], [4, 16, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
        )
        rows: gl.constexpr = gl.SliceLayout(
            1, gl.SliceLayout(2, gl.SliceLayout(3, raw))
        )
    width = gl.num_programs(0) * 64
    slot, valid = core._tile_slots(slots, 0, tile, length, width, capacity, 64, rows)
    lane_slot, lane_valid = core._lane_slots(slots, 0, tile, length, width, capacity)
    r = tile * 64 + gl.arange(0, 64, rows)
    if SWA:
        values, scales = core._load_swa_rows(
            cache, slot, valid, page_stride, raw, ".cv", lane_slot, lane_valid
        )
        c = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, raw)))
        b = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, raw)))
        gl.store(
            values_out
            + (r * 512)[:, None, None]
            + (c * 16)[None, :, None]
            + b[None, None, :],
            values,
        )
        gl.store(scales_out + (r * 32)[:, None] + c[None, :], scales)
    elif FRESH:
        flag, _ = core._tile_slots(fresh, 0, tile, length, width, 2, 64, rows)
        lane_flag, _ = core._lane_slots(fresh, 0, tile, length, width, 2)
        values, scales = core._load_global_rows(
            cache,
            slot,
            valid,
            page_stride,
            raw,
            ".cv",
            lane_slot,
            lane_valid,
            valid & (flag == 1),
            lane_valid & (lane_flag == 1),
        )
    else:
        values, scales = core._load_global_rows(
            cache, slot, valid, page_stride, raw, ".cv", lane_slot, lane_valid
        )
    if not SWA:
        sl: gl.constexpr = gl.SliceLayout(3, raw)
        c = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, sl)))
        s = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(1, sl)))
        w = gl.arange(
            0, 2, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, raw)))
        )
        at = (r * 32)[:, None, None] + (c * 2)[None, :, None] + s[None, None, :]
        gl.store(values_out + (2 * at)[:, :, :, None] + w[None, None, None, :], values)
        gl.store(scales_out + at, scales)


# A fronted launch's core reads the rows its front writes past the caches, by
# buffer loads (int32 offsets from one base), from cache fields that span the
# whole arena: rows under 2 GiB, between 2 and 4 GiB, and past 4 GiB of the
# field's base, two pages far apart in a tile, at the serving page strides
# (global-fresh: a KV source's, the window's pages' rows fresh).
@pytest.mark.parametrize("fmt", ["swa", "global", "global-fresh"])
def test_core_loads_rows_past_2gib(fmt):
    g = torch.Generator().manual_seed(23)
    stride, data, scale_bytes = {
        "swa": (1612800, 512, 16),
        "global": (23040, 256, 32),
        "global-fresh": (23040, 256, 32),
    }[fmt]
    pages = (9 << 29) // stride
    raw = torch.randint(0, 256, (pages * stride,), dtype=torch.uint8, device="cuda")
    cache = raw.as_strided(
        (pages, 64, data + scale_bytes), (stride, data + scale_bytes, 1)
    )
    # Window rows: consecutive in a page or two (one page under 2 GiB and one
    # past 4 GiB, two pages between 2 and 4 GiB); top-k rows anywhere.
    low, mid, far = 3, (5 << 29) // stride, pages - 2
    window = torch.cat(
        (
            low * 64 + torch.arange(40, 64),
            far * 64 + torch.arange(0, 40),
            mid * 64 + torch.arange(32, 64),
            (mid + 1) * 64 + torch.arange(0, 32),
        )
    )
    picked = torch.randint(0, pages * 64, (512,), generator=g)
    # Fresh rows among scattered ones in a top-k tile.
    picked[:5] = far * 64 + torch.arange(40, 45)
    slots = window if fmt == "swa" else torch.cat((window, picked))
    fresh = torch.isin(slots // 64, torch.tensor([low, mid, mid + 1, far]))
    # Negative slots and slots past the cache read nothing.
    slots[[5, 70]] = -1
    slots[9] = pages * 64
    slots = slots.int().cuda()
    n = slots.numel()
    values = torch.zeros(n, data, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(n, 32, dtype=torch.uint8, device="cuda")
    _cv_rows_kernel[(n // 64,)](
        cache,
        slots,
        n - 3,
        values if fmt == "swa" else values.view(torch.int32),
        scales,
        stride,
        pages * 64,
        fresh.int().cuda(),
        fmt == "swa",
        fmt == "global-fresh",
        num_warps=4,
        **extern_compile_options(),
    )
    torch.cuda.synchronize()
    live = (slots >= 0) & (slots < pages * 64)
    live[n - 3 :] = False
    at = slots.clamp(0, pages * 64 - 1).long()
    base = (at // 64) * stride
    row = at % 64
    want = raw[(base + row * data)[:, None] + torch.arange(data, device="cuda")]
    scale_at = base + 64 * data + row * scale_bytes
    if fmt == "swa":
        # A 16-byte chunk's scale: byte c // 2 of the row's 16.
        want_scales = raw[scale_at[:, None] + torch.arange(32, device="cuda") // 2]
    else:
        want_scales = raw[scale_at[:, None] + torch.arange(32, device="cuda")]
    want = torch.where(live[:, None], want, 0)
    want_scales = torch.where(live[:, None], want_scales, 0)
    assert torch.equal(values, want)
    assert torch.equal(scales, want_scales)
