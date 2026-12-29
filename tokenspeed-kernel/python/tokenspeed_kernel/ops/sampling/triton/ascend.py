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

"""Ascend Triton Philox4x32-10 coins for speculative chain and tree verification."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_ASCEND_CHAIN_VERIFY_COUNTER_DOMAIN = tl.constexpr(0x80000000)
_ASCEND_TREE_VERIFY_COUNTER_DOMAIN = tl.constexpr(0x40000000)
_PHILOX_M0 = tl.constexpr(0xD2511F53)
_PHILOX_M1 = tl.constexpr(0xCD9E8D57)
_PHILOX_W0 = tl.constexpr(0x9E3779B9)
_PHILOX_W1 = tl.constexpr(0xBB67AE85)
_MASK32 = tl.constexpr(0xFFFFFFFF)
_MIN_COIN = tl.constexpr(torch.finfo(torch.float32).tiny)


@triton.jit
def _philox4x32_10(seed, c0, c1, c2, c3):
    # Ascend BiShengIR lacks 64-bit umulhi and lowers 32-bit umulhi as signed
    # multiplication; compute unsigned 32x32->64 products explicitly in int64.
    k0 = seed & _MASK32
    k1 = (seed >> 32) & _MASK32
    x0 = c0 & _MASK32
    x1 = c1 & _MASK32
    x2 = c2 & _MASK32
    x3 = c3 & _MASK32
    for _ in tl.static_range(10):
        p0 = x0 * _PHILOX_M0
        p1 = x2 * _PHILOX_M1
        hi0 = (p0 >> 32) & _MASK32
        hi1 = (p1 >> 32) & _MASK32
        lo0 = p0 & _MASK32
        lo1 = p1 & _MASK32
        x0 = (hi1 ^ x1 ^ k0) & _MASK32
        x1 = lo1
        x2 = (hi0 ^ x3 ^ k1) & _MASK32
        x3 = lo0
        k0 = (k0 + _PHILOX_W0) & _MASK32
        k1 = (k1 + _PHILOX_W1) & _MASK32
    return x0


@triton.jit
def _ascend_positive_uniform(seed, c0, c1, c2, c3):
    bits = _philox4x32_10(seed, c0, c1, c2, c3)
    # 24 bits fit in non-negative int32; cast via int32 because Ascend vcast
    # does not lower uint32->float32.
    uniform = ((bits >> 8) & 0xFFFFFF).to(tl.int32).to(tl.float32) * (1.0 / (1 << 24))
    return tl.maximum(uniform, _MIN_COIN)


@triton.jit(
    do_not_specialize=["width", "slot_stride"],
    do_not_specialize_on_alignment=["width", "slot_stride"],
)
def _ascend_chain_verify_coins(
    slots_ptr,
    seed_pool_ptr,
    offsets_pool_ptr,
    coins_ptr,
    final_coins_ptr,
    width,
    slot_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots_ptr + row * slot_stride).to(tl.int64)
    seed = tl.load(seed_pool_ptr + slot).to(tl.int64)
    position = tl.load(offsets_pool_ptr + slot).to(tl.int64) & _MASK32
    round_tag = position | _ASCEND_CHAIN_VERIFY_COUNTER_DOMAIN

    depth = tl.arange(0, BLOCK).to(tl.int64)
    c0 = depth + 1
    c1 = tl.full((BLOCK,), 0, tl.int64) | round_tag
    accept_coins = _ascend_positive_uniform(seed, c0, c1, depth * 0, depth * 0)
    tl.store(coins_ptr + row * width + depth, accept_coins, depth < width)

    zero = tl.arange(0, 1).to(tl.int64)
    final_coin = _ascend_positive_uniform(seed, zero, zero | round_tag, zero, zero)
    tl.store(final_coins_ptr + row + zero, final_coin)


@register_kernel(
    "sampling",
    "chain_verify_coins",
    name="ascend_chain_verify_coins",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures("coins", "dense", {torch.float32}),
    priority=Priority.SPECIALIZED,
)
def ascend_chain_verify_coins(slots, seed_pool, offsets_pool, *, coins, final_coins):
    rows, width = coins.shape
    _ascend_chain_verify_coins[(rows,)](
        slots,
        seed_pool,
        offsets_pool,
        coins,
        final_coins,
        width,
        slots.stride(0),
        BLOCK=triton.next_power_of_2(width),
        num_warps=1,
    )


@triton.jit(
    do_not_specialize=[
        "num_nodes",
        "slot_stride",
        "depths_row_stride",
        "coins_row_stride",
    ],
    do_not_specialize_on_alignment=[
        "num_nodes",
        "slot_stride",
        "depths_row_stride",
        "coins_row_stride",
    ],
)
def _ascend_tree_verify_coins(
    req_pool_indices_ptr,
    seed_pool_ptr,
    offsets_pool_ptr,
    depths_ptr,
    coins_ptr,
    final_coins_ptr,
    num_nodes,
    slot_stride,
    depths_row_stride,
    coins_row_stride,
    N_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(req_pool_indices_ptr + row * slot_stride).to(tl.int64)
    seed = tl.load(seed_pool_ptr + slot).to(tl.int64)
    offset = tl.load(offsets_pool_ptr + slot).to(tl.int64)

    nodes = tl.arange(0, N_PAD).to(tl.int64)
    mask = nodes < num_nodes
    depth = tl.load(
        depths_ptr + row * depths_row_stride + nodes, mask=mask, other=1
    ).to(tl.int64)
    row_pos = offset + tl.maximum(depth - 1, 0)
    c0 = nodes + 1
    c1 = row_pos & _MASK32
    c2 = (row_pos >> 32) & _MASK32
    c3 = tl.full((N_PAD,), _ASCEND_TREE_VERIFY_COUNTER_DOMAIN, tl.int64)
    node_coins = _ascend_positive_uniform(seed, c0, c1, c2, c3)
    tl.store(coins_ptr + row * coins_row_stride + nodes, node_coins, mask=mask)

    zero = tl.arange(0, 1).to(tl.int64)
    c1_b = (offset & _MASK32) + zero
    c2_b = ((offset >> 32) & _MASK32) + zero
    c3_b = tl.full((1,), _ASCEND_TREE_VERIFY_COUNTER_DOMAIN, tl.int64)
    final_coin = _ascend_positive_uniform(seed, zero, c1_b, c2_b, c3_b)
    tl.store(final_coins_ptr + row + zero, final_coin)


@register_kernel(
    "sampling",
    "tree_verify_coins",
    name="ascend_tree_verify_coins",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures("coins", "dense", {torch.float32}),
    priority=Priority.SPECIALIZED,
)
def ascend_tree_verify_coins(
    req_pool_indices: torch.Tensor,
    seed_pool: torch.Tensor,
    offsets_pool: torch.Tensor,
    depths: torch.Tensor,
    coins: torch.Tensor,
    final_coins: torch.Tensor,
) -> None:
    bs, num_nodes = depths.shape
    _ascend_tree_verify_coins[(bs,)](
        req_pool_indices,
        seed_pool,
        offsets_pool,
        depths,
        coins,
        final_coins,
        num_nodes,
        req_pool_indices.stride(0),
        depths.stride(0),
        coins.stride(0),
        N_PAD=max(triton.next_power_of_2(num_nodes), 2),
        num_warps=1,
    )
