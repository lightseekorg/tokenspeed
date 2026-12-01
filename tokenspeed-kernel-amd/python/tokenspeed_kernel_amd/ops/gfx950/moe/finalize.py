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

"""Slot-sum MoE finalize of token-order route rows for gfx950.

Finalizes a MoE kernel's deferred output under the slot-sum contract
(``MoELayer.deferred_finalize_is_slot_sum``): each token's ``top_k`` BF16
route rows (row ``token * top_k + slot``, every row defined) times their FP32
weights, summed in FP32 slot order with one FMA per route and rounded to
BF16; an optional BF16 shared-expert row is then added in FP32 and the sum
rounded again. The arithmetic is the portable ``moe_finalize_add_shared``'s,
bit for bit.

The finalize is a stream: at prefill sizes it reads the route rows from HBM
once (GLM-5.3, 8192 tokens: 805 MB of routes, 100 MB of shared rows, 100 MB
out). A program owns ``BLOCK_M`` tokens by ``BLOCK_N`` columns, one token row
per wave pass and 16 bytes a lane, so every route load is one 1 KiB wave
access; all ``top_k`` loads (and the shared row's) are issued before the
first FMA, which keeps about 9 KiB in flight a wave. Buffer loads and stores
fetch nothing for rows past the tokens, without branches.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = [
    "gluon_moe_finalize_add_shared_supported_gfx950",
    "launch_gluon_moe_finalize_add_shared_gfx950",
]

# Waves of one program; each covers 512 columns of a chunk.
_NUM_WARPS = 4
# Token rows of one program.
_BLOCK_M = 1
# Widest row and most routes: every load of a row is in flight at once, up
# to (8 routes + the shared row) x 4 chunks of 16 bytes a lane (144 VGPRs).
_MAX_HIDDEN = 8192
_MAX_TOP_K = 8


def _finalize_launch_metadata(grid, kernel, args):
    m = args["num_tokens"]
    h = args["H"]
    k = args["TOP_K"]
    rows_in = k + int(args["HAS_SHARED"])
    return {
        "name": kernel.name,
        "bytes": m * (rows_in * h * 2 + k * 4 + h * 2),
    }


@gluon.jit(launch_metadata=_finalize_launch_metadata, do_not_specialize=("num_tokens",))
def gluon_moe_finalize_add_shared_gfx950(
    routes_ptr,
    weights_ptr,
    shared_ptr,
    out_ptr,
    num_tokens,
    ROUTE_STRIDE: gl.constexpr,
    H: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Finalize ``BLOCK_M`` whole token rows.

    ``routes_ptr`` holds BF16 rows ``token * TOP_K + slot`` of
    ``ROUTE_STRIDE`` elements (the first ``H`` are read), ``weights_ptr`` the
    FP32 ``[tokens, TOP_K]`` route weights, ``shared_ptr`` (with
    ``HAS_SHARED``) the BF16 ``[tokens, H]`` shared-expert rows, and
    ``out_ptr`` receives the BF16 ``[tokens, H]`` result. The waves split
    the columns, 8 a lane, in chunks of ``512 * num_warps``; the last chunk
    is masked past ``H``.
    """
    BLOCK_N: gl.constexpr = 512 * gl.num_warps()
    NUM_CHUNKS: gl.constexpr = (H + BLOCK_N - 1) // BLOCK_N
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [1, 64], [1, gl.num_warps()], [1, 0]
    )
    row0 = gl.program_id(0) * BLOCK_M
    # Route offsets grow with tokens * TOP_K * ROUTE_STRIDE: each program
    # advances its bases in 64 bits, and the tile offsets stay 32-bit.
    route_base = routes_ptr + row0.to(gl.int64) * (TOP_K * ROUTE_STRIDE)
    out_base = out_ptr + row0.to(gl.int64) * H
    shared_base = shared_ptr + row0.to(gl.int64) * H
    rows = gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    cols = gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    live = row0 + rows < num_tokens
    # The weights first: vmcnt retires in issue order, so the FMAs then wait
    # for each route row only.
    weights = ()
    for slot in gl.static_range(TOP_K):
        weights += (
            gl.load(weights_ptr + (row0 + rows) * TOP_K + slot, mask=live, other=0.0),
        )
    # Every load of the row is issued before the first store: the stores
    # may alias the loads as far as the compiler knows, so loads after a
    # store would wait for it. The route rows, read once, load with ``.cg``,
    # which streams them from HBM faster than the default policy (the shared
    # rows and the stores gain nothing from it).
    routes = ()
    shared = ()
    for chunk in gl.static_range(NUM_CHUNKS):
        tile_mask = live[:, None] & (chunk * BLOCK_N + cols < H)[None, :]
        for slot in gl.static_range(TOP_K):
            offsets = (rows * TOP_K + slot)[:, None] * ROUTE_STRIDE + (
                chunk * BLOCK_N + cols
            )[None, :]
            routes += (
                gl.amd.cdna4.buffer_load(
                    route_base, offsets, mask=tile_mask, cache=".cg"
                ),
            )
        if HAS_SHARED:
            tile = rows[:, None] * H + (chunk * BLOCK_N + cols)[None, :]
            shared += (gl.amd.cdna4.buffer_load(shared_base, tile, mask=tile_mask),)
    for chunk in gl.static_range(NUM_CHUNKS):
        acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, layout)
        for slot in gl.static_range(TOP_K):
            # One FMA per route in slot order, as the portable finalize does.
            acc = gl.fma(
                routes[chunk * TOP_K + slot].to(gl.float32), weights[slot][:, None], acc
            )
        result = acc.to(gl.bfloat16)
        if HAS_SHARED:
            result = (result.to(gl.float32) + shared[chunk].to(gl.float32)).to(
                gl.bfloat16
            )
        tile = rows[:, None] * H + (chunk * BLOCK_N + cols)[None, :]
        tile_mask = live[:, None] & (chunk * BLOCK_N + cols < H)[None, :]
        gl.amd.cdna4.buffer_store(result, out_base, tile, mask=tile_mask)


def gluon_moe_finalize_add_shared_supported_gfx950(hidden: int, top_k: int) -> bool:
    """Whether the kernel serves output width ``hidden`` and ``top_k`` routes
    a token: whole 16-byte lane pieces, and few enough route rows and
    columns that a row's loads all stay in flight in registers."""
    return hidden % 8 == 0 and 0 < hidden <= _MAX_HIDDEN and 0 < top_k <= _MAX_TOP_K


def launch_gluon_moe_finalize_add_shared_gfx950(
    route_outputs: torch.Tensor,
    route_weights: torch.Tensor,
    shared_outputs: torch.Tensor | None,
    hidden: int,
) -> torch.Tensor:
    """Finalize token-order route rows under the slot-sum contract.

    Args:
        route_outputs: BF16 ``[tokens * top_k, >= hidden]`` route rows with
            unit column stride, row ``token * top_k + slot``.
        route_weights: FP32 ``[tokens, top_k]`` contiguous route weights.
        shared_outputs: BF16 ``[tokens, hidden]`` contiguous shared-expert
            rows, or None.
        hidden: Output width; ``gluon_moe_finalize_add_shared_supported_gfx950``
            must accept it and ``top_k``.

    Returns:
        A new BF16 ``[tokens, hidden]`` tensor:
        ``bf16(bf16(sum_k w[t, k] * route[t * top_k + k]) + shared[t])``.
    """
    num_tokens, top_k = route_weights.shape
    if not gluon_moe_finalize_add_shared_supported_gfx950(hidden, top_k):
        raise ValueError(
            f"the gfx950 finalize does not serve hidden {hidden}, top_k {top_k}"
        )
    if (
        route_outputs.dtype != torch.bfloat16
        or route_outputs.ndim != 2
        or route_outputs.stride(1) != 1
        or route_outputs.shape[1] < hidden
        or route_outputs.shape[0] < num_tokens * top_k
    ):
        raise ValueError("route_outputs must be BF16 [tokens * top_k, >= hidden]")
    if route_weights.dtype != torch.float32 or not route_weights.is_contiguous():
        raise ValueError("route_weights must be contiguous FP32 [tokens, top_k]")
    if shared_outputs is not None and (
        shared_outputs.dtype != torch.bfloat16
        or shared_outputs.shape != (num_tokens, hidden)
        or not shared_outputs.is_contiguous()
    ):
        raise ValueError("shared_outputs must be contiguous BF16 [tokens, hidden]")
    out = torch.empty(
        (num_tokens, hidden), dtype=torch.bfloat16, device=route_outputs.device
    )
    if num_tokens == 0:
        return out
    # Buffer accesses take 32-bit byte offsets from each program's base.
    if (_BLOCK_M * top_k * route_outputs.stride(0)) * 2 >= 2**31:
        raise ValueError("route rows too wide for 32-bit tile offsets")
    grid = (triton.cdiv(num_tokens, _BLOCK_M),)
    gluon_moe_finalize_add_shared_gfx950[grid](
        route_outputs,
        route_weights,
        shared_outputs if shared_outputs is not None else out,
        out,
        num_tokens,
        ROUTE_STRIDE=route_outputs.stride(0),
        H=hidden,
        TOP_K=top_k,
        BLOCK_M=_BLOCK_M,
        HAS_SHARED=shared_outputs is not None,
        num_warps=_NUM_WARPS,
    )
    return out
