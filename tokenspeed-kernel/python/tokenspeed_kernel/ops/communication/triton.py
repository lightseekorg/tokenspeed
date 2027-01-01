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

import logging
import math
from dataclasses import dataclass
from typing import Any, List, Tuple

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.communication._triton.vocab_projection import VocabProjection
from tokenspeed_kernel.platform import current_platform, pdl_enabled

logger = logging.getLogger(__file__)


@triton.jit
def _pack_channel_shards_for_a2a_kernel(
    source,
    destination,
    N,
    M,
    D: tl.constexpr,
    P: tl.constexpr,
    S0,
    S1,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    peer = offsets // (M * D)
    row = offsets // D % M
    column = peer * D + offsets % D
    values = tl.load(
        source + row * S0 + column * S1, (offsets < P * M * D) & (row < N), other=0
    )
    tl.store(destination + offsets, values, offsets < P * M * D)


def triton_pack_channel_shards_for_a2a(
    inputs: torch.Tensor, workspace: torch.Tensor
) -> torch.Tensor:
    """Split channels across peers and zero-pad destination-rank-major A2A messages.

    Args:
        inputs: Local ``[N, P*D]`` rows; arbitrary positive strides are allowed.
        workspace: Contiguous ``[P, M, D]`` persistent scratch, with ``M >= N``.
            When used, every element is overwritten, including zero padding.

    Returns:
        Contiguous ``[P*M, D]`` send rows. For one contiguous input row and
        ``M == 1``, this aliases inputs without launching a kernel. Otherwise
        it aliases workspace. Neither case changes dtype or quantization.
    """
    if inputs.ndim != 2 or workspace.ndim != 3:
        raise ValueError("Channel-shard A2A packing expects [N,K] and [P,M,D]")
    peers, rows, shard = workspace.shape
    if (
        peers < 1
        or rows < 1
        or shard < 1
        or inputs.shape[0] > rows
        or inputs.shape[1] != peers * shard
        or not workspace.is_contiguous()
        or inputs.dtype != workspace.dtype
        or inputs.device != workspace.device
    ):
        raise ValueError("Incompatible channel-shard A2A packing workspace")
    if rows == 1 and inputs.shape[0] == 1 and inputs.is_contiguous():
        return inputs.view(peers, shard)
    _pack_channel_shards_for_a2a_kernel[(triton.cdiv(workspace.numel(), 1024),)](
        inputs,
        workspace,
        inputs.shape[0],
        rows,
        shard,
        peers,
        inputs.stride(0),
        inputs.stride(1),
        1024,
    )
    return workspace.view(peers * rows, shard)


@triton.jit(do_not_specialize=["first_row", "rows", "rank"])
def _push_head_rows_kernel(
    source,
    source_row_stride,
    peers,
    first_row,
    rows,
    width,
    rank,
    world,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
):
    # Every rank starts on a different peer, so no receiver takes all ranks' stores at once.
    peer = (tl.program_id(1) + rank) % world
    first = tl.program_id(0).to(tl.int64) * BLOCK_ROWS
    row = tl.arange(0, BLOCK_ROWS)
    source += first.to(tl.int64) * source_row_stride + peer * width
    base = tl.load(peers + peer).to(tl.pointer_type(source.dtype.element_ty))
    base += (first_row + first).to(tl.int64) * width
    for start in range(0, width, BLOCK_COLUMNS):
        column = start + tl.arange(0, BLOCK_COLUMNS)
        mask = (first + row[:, None] < rows) & (column[None, :] < width)
        values = tl.load(
            source + row[:, None] * source_row_stride + column[None, :], mask=mask
        )
        tl.store(base + row[:, None] * width + column[None, :], values, mask=mask)


def triton_push_head_rows(
    attended: torch.Tensor, heads: int, peers: torch.Tensor, first_row: int, rank: int
) -> None:
    """Store each peer's head block of every row straight into that peer's rows.

    Args:
        attended: ``[rows, padded_heads, dim]`` rows of this rank with every
            peer's heads in peer order (``heads`` each), padding after; unit
            stride over heads and dim.
        heads: Heads of one peer's block.
        peers: int64 ``[world]`` base addresses of every peer's
            ``[*, heads, dim]`` buffer (this rank's own included), in peer
            order; the buffers hold ``attended``'s dtype.
        first_row: Row of this rank's first row in every peer's buffer.
        rank: This rank's index among ``peers``.
    """
    rows, padded_heads, dim = attended.shape
    world = peers.numel()
    # The fastest tile and warp count of a sweep over 8000 rows on 8 ranks.
    block_rows = 8
    if (
        attended.stride(2) != 1
        or attended.stride(1) != dim
        or world * heads > padded_heads
        or peers.dtype != torch.int64
        or not peers.is_contiguous()
        or not 0 <= rank < world
        # Offsets inside a tile stay int32.
        or (block_rows - 1) * attended.stride(0) + heads * dim > 2**31 - 1
    ):
        raise ValueError("Incompatible head-row push")
    if rows == 0:
        return
    _push_head_rows_kernel[(triton.cdiv(rows, block_rows), world)](
        attended,
        attended.stride(0),
        peers,
        first_row,
        rows,
        heads * dim,
        rank,
        world,
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=2048,
        num_warps=16,
    )


__all__ = [
    "VocabProjection",
    "triton_pack_channel_shards_for_a2a",
    "triton_push_head_rows",
    "create_state",
    "TritonRSAGState",
    "symm_allreduce_residual_rmsnorm",
    "reduce_scatter",
    "all_gather",
    "all_gather_inner",
    "create_dp_sampling_state",
    "dp_sampling_gather",
    "dp_sampling_swap",
    "gather_mailbox_blocks",
    "rank_ordered_fold",
]


allreduce_residual_rmsnorm_states = {}


@dataclass
class TritonRSAGState:
    group: dist.ProcessGroup
    rank_in_group: int
    world_size: int
    device: torch.device
    max_token_num: int
    hidden_dim: int
    comm_buff: torch.Tensor | None
    symm_mem_hdl: object | None
    ag_mailbox: torch.Tensor | None = None
    ag_slot_vecs: int = 0


@dataclass
class DpSamplingState:
    """Symmetric-memory workspace reused across graph replays.

    recv_logits stores this rank's request shard as [max_reqs_per_rank, N, V].
    Verify buffers store full padded-batch outputs:
    recv_predict[max_pad_bs, N], recv_accept_idx[max_pad_bs, N], and
    recv_accept_len[max_pad_bs].
    """

    group: dist.ProcessGroup
    rank_in_group: int
    tp_size: int
    device: torch.device

    max_pad_bs: int
    num_tokens_per_req: int
    vocab_size: int
    logits_dtype: torch.dtype

    recv_logits: torch.Tensor | None = None
    recv_predict: torch.Tensor | None = None
    recv_accept_idx: torch.Tensor | None = None
    recv_accept_len: torch.Tensor | None = None

    # Keep handles alive; kernels use their peer pointers and signal pads.
    recv_logits_hdl: Any | None = None
    recv_predict_hdl: Any | None = None
    recv_accept_idx_hdl: Any | None = None
    recv_accept_len_hdl: Any | None = None

    recv_logits_peer_ptrs: torch.Tensor | None = None
    recv_predict_peer_ptrs: torch.Tensor | None = None
    recv_accept_idx_peer_ptrs: torch.Tensor | None = None
    recv_accept_len_peer_ptrs: torch.Tensor | None = None
    flags_peer_ptrs: torch.Tensor | None = None


# ------------------------------------------------------------------------------
# Low-level PTX helpers
# ------------------------------------------------------------------------------


@triton.jit
def multimem_ld_reduce_128(multicast_ptrs, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $5, 1;
            @!%p0 bra end;
            multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];
            end:
        }
        """,
        "=r,=r,=r,=r,l,r",
        args=[multicast_ptrs, mask.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def multimem_st_128(multicast_ptrs, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            multimem.st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[multicast_ptrs, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def local_ld_128(in_ptr, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $5, 1;
            @!%p0 bra end;
            ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];
            end:
        }
        """,
        "=r,=r,=r,=r,l,r",
        args=[in_ptr, mask.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def local_st_128(out_put, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[out_put, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def get_tid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def get_ntid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def get_flat_tid():
    tid_x, tid_y, tid_z = get_tid()
    ntid_x, ntid_y, _ = get_ntid()
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def get_flat_bid():
    return (
        tl.program_id(2) * tl.num_programs(1) * tl.num_programs(0)
        + tl.program_id(1) * tl.num_programs(0)
        + tl.program_id(0)
    )


@triton.jit
def sync_threads():
    tl.inline_asm_elementwise(
        "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


# ------------------------------------------------------------------------------
# Signal barriers
# ------------------------------------------------------------------------------


@triton.jit
def send_signal(addrs, sem: tl.constexpr):
    if sem == "relaxed":
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32   %tmp32_<1>;
                .reg .pred  %p<1>;

                send_signal:
                    atom.global.relaxed.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                    setp.eq.u32 %p0, %tmp32_0, 0;
                    @!%p0 bra send_signal;
            }
            """,
            "=r, l",
            [addrs],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    elif sem == "acq_rel":
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32   %tmp32_<1>;
                .reg .pred  %p<1>;

                send_signal:
                    atom.global.release.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                    setp.eq.u32 %p0, %tmp32_0, 0;
                    @!%p0 bra send_signal;
            }
            """,
            "=r, l",
            [addrs],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        raise RuntimeError(f"Unrecognized sem: {sem}")


@triton.jit
def wait_signal(addrs, sem: tl.constexpr):
    if sem == "relaxed":
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32   %tmp32_<1>;
                .reg .pred  %p<1>;

                wait_signal:
                    atom.global.sys.relaxed.cas.b32 %tmp32_0, [$1], 1, 0;
                    setp.eq.u32 %p0, %tmp32_0, 1;
                    @!%p0 bra wait_signal;
            }
            """,
            "=r, l",
            [addrs],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    elif sem == "acq_rel":
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32   %tmp32_<1>;
                .reg .pred  %p<1>;

                wait_signal:
                    atom.global.sys.acquire.cas.b32 %tmp32_0, [$1], 1, 0;
                    setp.eq.u32 %p0, %tmp32_0, 1;
                    @!%p0 bra wait_signal;
            }
            """,
            "=r, l",
            [addrs],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    else:
        raise RuntimeError(f"Unrecognized sem: {sem}")


@triton.jit
def blockwise_barrier(
    signal_pad_ptrs,
    block_id,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    sem: tl.constexpr,
):
    if block_id is None:
        block_id = get_flat_bid()
    flat_tid = get_flat_tid()

    remote_ranks = tl.arange(0, triton.next_power_of_2(world_size))
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(
        signal_pad_ptrs + remote_ranks, mask=remote_ranks < world_size, other=0
    ).to(tl.pointer_type(tl.uint32))
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if flat_tid < world_size:
        send_signal(send_addrs, sem)
        wait_signal(wait_addrs, sem)


@triton.jit
def send_signal_to_peers(
    signal_ptrs,
    block_id,
    rank: tl.constexpr,
    world_size: tl.constexpr,
):
    for peer in tl.static_range(0, world_size):
        remote_signal = tl.load(signal_ptrs + peer).to(tl.pointer_type(tl.uint32))
        send_addr = remote_signal + block_id * world_size + rank
        # The CAS returns the signal's own type, uint32.
        send_old = tl.full((), 1, tl.uint32)
        while send_old != 0:
            send_old = tl.atomic_cas(send_addr, 0, 1, sem="release", scope="sys")


@triton.jit
def wait_signal_from_peers(
    local_signal,
    block_id,
    world_size: tl.constexpr,
):
    for peer in tl.static_range(0, world_size):
        wait_addr = local_signal + block_id * world_size + peer
        wait_old = tl.full((), 0, tl.uint32)
        while wait_old != 1:
            wait_old = tl.atomic_cas(wait_addr, 1, 0, sem="acquire", scope="sys")


@triton.jit
def symm_mem_barrier(
    signal_pad_ptrs_dev,
    block_id,
    rank: tl.constexpr,
    world_size: tl.constexpr,
):
    signal_ptrs = signal_pad_ptrs_dev.to(tl.pointer_type(tl.uint64))
    local_signal = tl.load(signal_ptrs + rank).to(tl.pointer_type(tl.uint32))
    send_signal_to_peers(signal_ptrs, block_id, rank, world_size)
    wait_signal_from_peers(local_signal, block_id, world_size)


# ------------------------------------------------------------------------------
# Batch-DP speculative verify helpers
# ------------------------------------------------------------------------------


@triton.jit
def _dp_sampling_swap_kernel(
    local_logits,
    recv_logits_ptrs_dev,
    # The padded batch changes step to step; runtime so every bucket shares
    # one binary.
    REQS_PER_RANK,
    N: tl.constexpr,
    V_LOCAL: tl.constexpr,
    V: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    LOGITS_DTYPE_CODE: tl.constexpr,
):
    pid = tl.program_id(0)
    vocab_blocks = tl.cdiv(V_LOCAL, BLOCK_SIZE)

    vocab_block = pid % vocab_blocks
    tmp = pid // vocab_blocks
    draft_pos = tmp % N
    tmp = tmp // N
    local_req = tmp % REQS_PER_RANK
    dst_rank = tmp // REQS_PER_RANK

    offsets = vocab_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < V_LOCAL

    src_row = dst_rank * REQS_PER_RANK * N + local_req * N + draft_pos
    vals = tl.load(local_logits + src_row * V_LOCAL + offsets, mask=mask)

    peer_ptrs = recv_logits_ptrs_dev.to(tl.pointer_type(tl.uint64))
    if LOGITS_DTYPE_CODE == 0:
        peer_base = tl.load(peer_ptrs + dst_rank).to(tl.pointer_type(tl.bfloat16))
    elif LOGITS_DTYPE_CODE == 1:
        peer_base = tl.load(peer_ptrs + dst_rank).to(tl.pointer_type(tl.float16))
    else:
        peer_base = tl.load(peer_ptrs + dst_rank).to(tl.pointer_type(tl.float32))

    dst_offset = local_req * N * V + draft_pos * V + RANK * V_LOCAL + offsets
    tl.store(peer_base + dst_offset, vals, mask=mask)


@triton.jit
def _dp_sampling_swap_barrier_kernel(
    signal_pad_ptrs_dev,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    symm_mem_barrier(signal_pad_ptrs_dev, 0, RANK, WORLD_SIZE)


@triton.jit
def _dp_sampling_gather_kernel(
    predict_local,
    accept_index_local,
    accept_length_local,
    recv_predict_ptrs_dev,
    recv_accept_idx_ptrs_dev,
    recv_accept_len_ptrs_dev,
    # The padded batch changes step to step; runtime so every bucket shares
    # one binary.
    REQS_PER_RANK,
    N: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    local_req = pid % REQS_PER_RANK
    dst_rank = pid // REQS_PER_RANK

    offsets = tl.arange(0, BLOCK_N)
    mask = offsets < N

    src_base = local_req * N
    pred_vals = tl.load(predict_local + src_base + offsets, mask=mask)
    accept_idx_vals = tl.load(accept_index_local + src_base + offsets, mask=mask)
    accept_len_val = tl.load(accept_length_local + local_req)

    pred_ptrs = recv_predict_ptrs_dev.to(tl.pointer_type(tl.uint64))
    accept_idx_ptrs = recv_accept_idx_ptrs_dev.to(tl.pointer_type(tl.uint64))
    accept_len_ptrs = recv_accept_len_ptrs_dev.to(tl.pointer_type(tl.uint64))

    pred_peer = tl.load(pred_ptrs + dst_rank).to(tl.pointer_type(tl.int32))
    accept_idx_peer = tl.load(accept_idx_ptrs + dst_rank).to(tl.pointer_type(tl.int32))
    accept_len_peer = tl.load(accept_len_ptrs + dst_rank).to(tl.pointer_type(tl.int32))

    dst_row = RANK * REQS_PER_RANK + local_req
    dst_base = dst_row * N
    tl.store(pred_peer + dst_base + offsets, pred_vals, mask=mask)
    tl.store(accept_idx_peer + dst_base + offsets, accept_idx_vals, mask=mask)
    tl.store(accept_len_peer + dst_row, accept_len_val)


@triton.jit
def _dp_sampling_gather_barrier_kernel(
    signal_pad_ptrs_dev,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    symm_mem_barrier(signal_pad_ptrs_dev, 0, RANK, WORLD_SIZE)


def _logits_dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    if dtype == torch.float32:
        return "fp32"
    raise AssertionError(f"Unsupported dp-sampling logits dtype: {dtype}")


def _logits_dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 0
    if dtype == torch.float16:
        return 1
    if dtype == torch.float32:
        return 2
    raise AssertionError(f"Unsupported dp-sampling logits dtype: {dtype}")


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _alloc_symm(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    group: dist.ProcessGroup,
):
    with torch.inference_mode(False), torch.no_grad():
        tensor = symm_mem.empty(shape, dtype=dtype, device=device)
    handle = symm_mem.rendezvous(tensor, group=group)
    return tensor, handle


def _peer_ptrs_dev(
    handle: Any,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    world_size: int,
    device: torch.device,
) -> torch.Tensor:
    ptrs = [
        handle.get_buffer(peer, shape, dtype, storage_offset=0).data_ptr()
        for peer in range(world_size)
    ]
    return torch.tensor(ptrs, dtype=torch.uint64, device=device)


def create_dp_sampling_state(
    *,
    group: dist.ProcessGroup,
    rank_in_group: int,
    tp_size: int,
    max_pad_bs: int,
    num_tokens_per_req: int,
    vocab_size: int,
    logits_dtype: torch.dtype,
    device: torch.device,
) -> DpSamplingState:
    """Allocate symmetric-memory buffers and peer pointer tables.

    Logits storage is [max_reqs_per_rank, N, V] per rank, where
    max_reqs_per_rank=max_pad_bs/TP. Verify-output storage is full-batch:
    predict[max_pad_bs, N], accept_index[max_pad_bs, N], and
    accept_length[max_pad_bs].
    """
    assert isinstance(
        group, dist.ProcessGroup
    ), f"Expected ProcessGroup, got {type(group)}"
    assert rank_in_group == dist.get_rank(group), (
        f"rank_in_group={rank_in_group} does not match process-group rank "
        f"{dist.get_rank(group)}"
    )
    assert tp_size == group.size(), f"tp_size={tp_size} != group.size()={group.size()}"
    assert max_pad_bs % tp_size == 0
    assert vocab_size % tp_size == 0
    assert num_tokens_per_req >= 1
    _logits_dtype_name(logits_dtype)

    max_reqs_per_rank = max_pad_bs // tp_size
    v_local = vocab_size // tp_size
    swap_block_size = min(1024, _next_power_of_2(v_local))
    gather_block_n = min(1024, _next_power_of_2(num_tokens_per_req))
    swap_max_blocks = (
        tp_size
        * max_reqs_per_rank
        * num_tokens_per_req
        * triton.cdiv(v_local, swap_block_size)
    )
    gather_max_blocks = tp_size * max_reqs_per_rank
    signal_pad_bytes = max(swap_max_blocks, gather_max_blocks) * tp_size * 4
    symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), signal_pad_bytes))

    recv_logits, recv_logits_hdl = _alloc_symm(
        (max_reqs_per_rank, num_tokens_per_req, vocab_size), logits_dtype, device, group
    )
    recv_predict, recv_predict_hdl = _alloc_symm(
        (max_pad_bs, num_tokens_per_req), torch.int32, device, group
    )
    recv_accept_idx, recv_accept_idx_hdl = _alloc_symm(
        (max_pad_bs, num_tokens_per_req), torch.int32, device, group
    )
    recv_accept_len, recv_accept_len_hdl = _alloc_symm(
        (max_pad_bs,), torch.int32, device, group
    )

    return DpSamplingState(
        group=group,
        rank_in_group=rank_in_group,
        tp_size=tp_size,
        device=device,
        max_pad_bs=max_pad_bs,
        num_tokens_per_req=num_tokens_per_req,
        vocab_size=vocab_size,
        logits_dtype=logits_dtype,
        recv_logits=recv_logits,
        recv_predict=recv_predict,
        recv_accept_idx=recv_accept_idx,
        recv_accept_len=recv_accept_len,
        recv_logits_hdl=recv_logits_hdl,
        recv_predict_hdl=recv_predict_hdl,
        recv_accept_idx_hdl=recv_accept_idx_hdl,
        recv_accept_len_hdl=recv_accept_len_hdl,
        recv_logits_peer_ptrs=_peer_ptrs_dev(
            recv_logits_hdl, recv_logits.shape, recv_logits.dtype, tp_size, device
        ),
        recv_predict_peer_ptrs=_peer_ptrs_dev(
            recv_predict_hdl, recv_predict.shape, recv_predict.dtype, tp_size, device
        ),
        recv_accept_idx_peer_ptrs=_peer_ptrs_dev(
            recv_accept_idx_hdl,
            recv_accept_idx.shape,
            recv_accept_idx.dtype,
            tp_size,
            device,
        ),
        recv_accept_len_peer_ptrs=_peer_ptrs_dev(
            recv_accept_len_hdl,
            recv_accept_len.shape,
            recv_accept_len.dtype,
            tp_size,
            device,
        ),
        flags_peer_ptrs=recv_logits_hdl.signal_pad_ptrs_dev,
    )


def dp_sampling_swap(
    state: DpSamplingState,
    local_logits: torch.Tensor,
    *,
    pad_bs: int,
) -> torch.Tensor:
    """Move logits from vocab shards to request shards.

    Input is local_logits[pad_bs * N, V_local] on each rank, where
    V_local=V/TP. Output is a view of state.recv_logits with shape
    [reqs_per_rank * N, V] for this rank's reqs_per_rank=pad_bs/TP
    requests.
    Returned row local_req * N + d is global request
    rank * reqs_per_rank + local_req at draft position d.
    """
    tp_size = state.tp_size
    n = state.num_tokens_per_req
    vocab_size = state.vocab_size
    assert pad_bs <= state.max_pad_bs
    assert pad_bs % tp_size == 0
    assert vocab_size % tp_size == 0
    assert local_logits.is_cuda and local_logits.is_contiguous()
    assert local_logits.dtype == state.logits_dtype

    reqs_per_rank = pad_bs // tp_size
    v_local = vocab_size // tp_size
    expected_shape = (pad_bs * n, v_local)
    assert (
        tuple(local_logits.shape) == expected_shape
    ), f"local_logits shape {tuple(local_logits.shape)} != {expected_shape}"
    assert state.recv_logits is not None
    assert state.recv_logits_peer_ptrs is not None
    assert state.flags_peer_ptrs is not None

    block_size = min(1024, _next_power_of_2(v_local))
    grid = (tp_size * reqs_per_rank * n * triton.cdiv(v_local, block_size),)
    _dp_sampling_swap_kernel[grid](
        local_logits,
        state.recv_logits_peer_ptrs,
        REQS_PER_RANK=reqs_per_rank,
        N=n,
        V_LOCAL=v_local,
        V=vocab_size,
        RANK=state.rank_in_group,
        WORLD_SIZE=tp_size,
        BLOCK_SIZE=block_size,
        LOGITS_DTYPE_CODE=_logits_dtype_code(state.logits_dtype),
        num_warps=4,
    )
    _dp_sampling_swap_barrier_kernel[(1,)](
        state.flags_peer_ptrs,
        RANK=state.rank_in_group,
        WORLD_SIZE=tp_size,
        num_warps=1,
    )
    return state.recv_logits[:reqs_per_rank].view(reqs_per_rank * n, vocab_size)


def dp_sampling_gather(
    state: DpSamplingState,
    predict_local: torch.Tensor,
    accept_index_local: torch.Tensor,
    accept_length_local: torch.Tensor,
    *,
    pad_bs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather per-rank verify outputs into full padded-batch buffers.

    Inputs are predict_local[reqs_per_rank, N],
    accept_index_local[reqs_per_rank, N], and
    accept_length_local[reqs_per_rank].
    Returns views predict[pad_bs, N], accept_index[pad_bs, N], and
    accept_length[pad_bs] from symmetric memory.
    Row r from source rank src lands at src * reqs_per_rank + r.
    """
    tp_size = state.tp_size
    n = state.num_tokens_per_req
    assert pad_bs <= state.max_pad_bs
    assert pad_bs % tp_size == 0

    reqs_per_rank = pad_bs // tp_size
    assert tuple(predict_local.shape) == (reqs_per_rank, n)
    assert tuple(accept_index_local.shape) == (reqs_per_rank, n)
    assert tuple(accept_length_local.shape) == (reqs_per_rank,)
    assert predict_local.is_cuda and predict_local.is_contiguous()
    assert accept_index_local.is_cuda and accept_index_local.is_contiguous()
    assert accept_length_local.is_cuda and accept_length_local.is_contiguous()
    assert predict_local.dtype == torch.int32
    assert accept_index_local.dtype == torch.int32
    assert accept_length_local.dtype == torch.int32
    assert state.recv_predict is not None
    assert state.recv_accept_idx is not None
    assert state.recv_accept_len is not None
    assert state.recv_predict_peer_ptrs is not None
    assert state.recv_accept_idx_peer_ptrs is not None
    assert state.recv_accept_len_peer_ptrs is not None
    assert state.flags_peer_ptrs is not None

    block_n = min(1024, _next_power_of_2(n))
    grid = (tp_size * reqs_per_rank,)
    _dp_sampling_gather_kernel[grid](
        predict_local,
        accept_index_local,
        accept_length_local,
        state.recv_predict_peer_ptrs,
        state.recv_accept_idx_peer_ptrs,
        state.recv_accept_len_peer_ptrs,
        REQS_PER_RANK=reqs_per_rank,
        N=n,
        RANK=state.rank_in_group,
        WORLD_SIZE=tp_size,
        BLOCK_N=block_n,
        num_warps=1,
    )
    _dp_sampling_gather_barrier_kernel[(1,)](
        state.flags_peer_ptrs,
        RANK=state.rank_in_group,
        WORLD_SIZE=tp_size,
        num_warps=1,
    )
    return (
        state.recv_predict[:pad_bs],
        state.recv_accept_idx[:pad_bs],
        state.recv_accept_len[:pad_bs],
    )


# ------------------------------------------------------------------------------
# Shared utilities
# ------------------------------------------------------------------------------


def _get_available_gpu_memory(gpu_id: int, empty_cache: bool = True) -> float:
    if torch.cuda.current_device() != gpu_id:
        logger.warning(
            f"current device is not {gpu_id}, but {torch.cuda.current_device()}, which may cause useless memory allocation for torch CUDA context."
        )
    if empty_cache:
        torch.cuda.empty_cache()
    free_gpu_memory, _ = torch.cuda.mem_get_info(gpu_id)
    return free_gpu_memory / (1 << 30)


# ------------------------------------------------------------------------------
# RS/AG helpers
# ------------------------------------------------------------------------------


def rsag_get_token_dist(state: TritonRSAGState, total_tokens_in_group: int) -> list:
    token_list_in_group = []
    for rank in range(state.world_size):
        num_tokens_per_rank = total_tokens_in_group // state.world_size + (
            1 if (rank < total_tokens_in_group % state.world_size) else 0
        )
        token_list_in_group.append(num_tokens_per_rank)
    return token_list_in_group


def rsag_get_context(
    state: TritonRSAGState, token_list_in_group: list
) -> Tuple[int, int, int]:
    total_num_tokens = sum(token_list_in_group)
    assert (
        total_num_tokens <= state.max_token_num
    ), f"The inner comm buffer is too small: {total_num_tokens=} is not <= {state.max_token_num=}"
    local_num_tokens = token_list_in_group[state.rank_in_group]
    local_token_offset = sum(token_list_in_group[: state.rank_in_group])
    return total_num_tokens, local_num_tokens, local_token_offset


def rsag_resize_hidden_if_needed(state: TritonRSAGState, hidden_size: int):
    hidden_size_bak, comm_buff_bak = state.hidden_dim, state.comm_buff
    if hidden_size < hidden_size_bak:
        state.hidden_dim = hidden_size
        state.comm_buff = comm_buff_bak.reshape(-1)[
            : state.max_token_num * state.hidden_dim
        ].reshape(state.max_token_num, state.hidden_dim)
    return hidden_size_bak, comm_buff_bak


def rsag_restore_hidden(
    state: TritonRSAGState, hidden_size_bak: int, comm_buff_bak: torch.Tensor
) -> None:
    if state.hidden_dim != hidden_size_bak:
        state.hidden_dim = hidden_size_bak
        state.comm_buff = comm_buff_bak


# ------------------------------------------------------------------------------
# NVIDIA Triton RS/AG
# ------------------------------------------------------------------------------

# One 16-byte vector per thread. Reduce-scatter sizes its grid to the
# busiest rank. Gather CTAs also copy the full result on every rank.
_RSAG_BLOCK_THREADS = 1024
_RSAG_NUMEL_PER_THREAD = 8
_RSAG_MIN_BLOCKS = 4
_RSAG_MAX_BLOCKS = 32
_RSAG_TOKEN_ALL_GATHER_BLOCKS = 96
# Larger gathers stream through the same slots without tripling prefill capacity.
_AG_SLOT_BYTES = 2 << 20


def nvidia_rsag_get_launch_config(
    local_numel: int, num_blocks: int | None = None
) -> Tuple[int, int, int, int]:
    warp_size = 32
    max_block_size = _RSAG_BLOCK_THREADS
    bytes_per_thread = 16
    numel_per_thread = _RSAG_NUMEL_PER_THREAD
    assert (
        local_numel % numel_per_thread == 0
    ), f"The number of elements must be {bytes_per_thread} bytes aligned"
    block_size = max_block_size
    num_warps = max_block_size // warp_size
    num_blocks = _RSAG_MIN_BLOCKS if num_blocks is None else num_blocks
    return num_blocks, block_size, num_warps, numel_per_thread


def nvidia_rsag_reduce_scatter_num_blocks(
    token_list_in_group: list[int], hidden_size: int
) -> int:
    """Choose how many CTAs (grid blocks) the reduce-scatter kernel launches.

    The multimem kernel is a grid-stride loop, so the block count is a free
    tuning knob rather than dictated by the data: more CTAs expose more
    parallelism on a large payload, fewer avoid cross-CTA barrier cost on a small
    one. The count is sized from the busiest rank in the group
    (``max(token_list_in_group)``) because a collective must launch an identical
    grid on every rank for the kernel's per-CTA cross-rank barrier to pair up.

    Args:
        token_list_in_group: Per-rank token counts participating in this
            collective (identical on every rank).
        hidden_size: Hidden dimension, i.e. elements per token.

    Returns:
        A power of two in ``[_RSAG_MIN_BLOCKS, _RSAG_MAX_BLOCKS]``: enough CTAs
        for roughly one grid-stride pass over the busiest rank's payload, floored
        and capped, then rounded up to a power of two. The cap is exactly what
        ``nvidia_create_rsag_state`` reserves signal-pad slots for.
    """
    # Elements one CTA sweeps per grid-stride step (threads * elems-per-thread).
    numel_per_program = _RSAG_BLOCK_THREADS * _RSAG_NUMEL_PER_THREAD
    max_local_numel = max(token_list_in_group) * hidden_size
    needed_blocks = max(
        _RSAG_MIN_BLOCKS, triton.cdiv(max_local_numel, numel_per_program)
    )
    return min(_RSAG_MAX_BLOCKS, triton.next_power_of_2(needed_blocks))


@triton.jit
def nvidia_rsag_reduce_scatter_kernel(
    output_ptr,
    multicast_ptr,
    signal_pad_ptr,
    numel,
    offset,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
) -> None:
    numel_vec = numel // NUMEL_PER_THREAD
    offset_vec = tl.cast(offset // NUMEL_PER_THREAD, tl.int64)
    pid = tl.program_id(axis=0)
    tid = get_flat_tid()
    block_start = pid * BLOCK_SIZE

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    blockwise_barrier(signal_pad_ptr, None, RANK, WORLD_SIZE, sem="relaxed")
    sync_threads()

    while block_start < numel_vec:
        thread_offset = block_start + tid
        mask = thread_offset < numel_vec
        thread_offset64 = tl.cast(thread_offset, tl.int64)
        in_ptr = (
            multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64))
            + (offset_vec + thread_offset64) * 2
        )
        out_ptr = output_ptr.to(tl.pointer_type(tl.uint64)) + thread_offset64 * 2
        x, y, z, w = multimem_ld_reduce_128(in_ptr, mask)
        local_st_128(out_ptr, x, y, z, w, mask)
        block_start += tl.num_programs(axis=0) * BLOCK_SIZE

    sync_threads()
    blockwise_barrier(signal_pad_ptr, None, RANK, WORLD_SIZE, sem="acq_rel")


@triton.jit
def _add3_bf16x2(a, b, c):
    # Accumulate in the same FP32 order as add3 and round only the final sum.
    lo = (
        (a << 16).to(tl.float32, bitcast=True)
        + (b << 16).to(tl.float32, bitcast=True)
        + (c << 16).to(tl.float32, bitcast=True)
    )
    hi = (
        (a & 0xFFFF0000).to(tl.float32, bitcast=True)
        + (b & 0xFFFF0000).to(tl.float32, bitcast=True)
        + (c & 0xFFFF0000).to(tl.float32, bitcast=True)
    )
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _lamport_copy(src, dst, mask):
    # Add3 rounds NaNs to canonical BF16, so two negative NaNs (0xffffffff)
    # mark a word still in flight. Reset it for the next use of this slot.
    tl.inline_asm_elementwise(
        """
        {
            .reg .pred p;
            .reg .b32 a, b, c, d;
            .reg .u64 now, deadline;
            setp.eq.s32 p, $3, 0;
            @p bra SKIP;
            mov.u64 deadline, %globaltimer;
            add.u64 deadline, deadline, 60000000000;
        POLL:
            ld.relaxed.sys.global.v4.b32 {a,b,c,d}, [$1];
            setp.eq.u32 p, a, 0xffffffff;
            setp.eq.or.u32 p, b, 0xffffffff, p;
            setp.eq.or.u32 p, c, 0xffffffff, p;
            setp.eq.or.u32 p, d, 0xffffffff, p;
            @!p bra READY;
            mov.u64 now, %globaltimer;
            setp.lt.u64 p, now, deadline;
            @p bra POLL;
            trap;
        READY:
            st.global.v4.b32 [$2], {a,b,c,d};
            mov.b32 a, 0xffffffff;
            st.global.v4.b32 [$1], {a,a,a,a};
        SKIP:
            mov.u32 $0, 0;
        }
        """,
        constraints="=r,l,l,r,~{memory}",
        args=[src, dst, mask.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit(do_not_specialize=["local_vecs", "offset_vecs", "total_vecs"])
def nvidia_rsag_all_gather_kernel(
    input_ptr,
    addends,
    output_ptr,
    multicast_ptr,
    mailbox,
    signal_pad_ptr,
    local_vecs,
    offset_vecs,
    total_vecs,
    slot_vecs,
    BLOCK_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    tid = get_flat_tid()
    stride = grid * BLOCK_SIZE
    first = offset_vecs.to(tl.int64)
    last = first + local_vecs
    remote = multicast_ptr.to(tl.pointer_type(tl.uint64))
    output = output_ptr.to(tl.pointer_type(tl.uint64))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    # Each CTA owns the same stripe on every rank, including across graph replays.
    counter = mailbox + 3 * tl.cast(slot_vecs, tl.int64) * 2 + pid
    slot = tl.load(counter)
    chunk = tl.full((), 0, tl.int64)
    while chunk < total_vecs:
        size = tl.minimum(total_vecs - chunk, slot_vecs)
        data = slot * slot_vecs * 2

        # Intersect the rank's slice with this stripe, including partial tiles.
        start = tl.maximum(first - chunk, 0)
        stop = tl.minimum(last - chunk, size)
        block = start // stride * stride + pid * BLOCK_SIZE
        while block < stop:
            i = block + tid
            mask = (i >= start) & (i < stop)
            src = (chunk + i - first) * 2
            x, y, z, w = local_ld_128(
                input_ptr.to(tl.pointer_type(tl.uint64)) + src, mask
            )
            if addends is not None:
                b = local_ld_128(addends[0].to(tl.pointer_type(tl.uint64)) + src, mask)
                c = local_ld_128(addends[1].to(tl.pointer_type(tl.uint64)) + src, mask)
                x = _add3_bf16x2(x, b[0], c[0])
                y = _add3_bf16x2(y, b[1], c[1])
                z = _add3_bf16x2(z, b[2], c[2])
                w = _add3_bf16x2(w, b[3], c[3])
            multimem_st_128(remote + data + i * 2, x, y, z, w, mask)
            block += stride

        # Plain gathers preserve arbitrary bits, including the Lamport sentinel.
        # Add3 can poll data directly. Only the signaling lanes wait for empty peers.
        if addends is None:
            sync_threads()
        blockwise_barrier(signal_pad_ptr, None, RANK, WORLD_SIZE, sem="acq_rel")
        if addends is None:
            if tid < WORLD_SIZE:
                tl.inline_asm_elementwise(
                    "fence.proxy.alias;",
                    "=r,~{memory}",
                    [],
                    dtype=tl.int32,
                    is_pure=False,
                    pack=1,
                )
            sync_threads()

        block = tl.cast(pid, tl.int64) * BLOCK_SIZE
        while block < size:
            i = block + tid
            mask = i < size
            src = mailbox + data + i * 2
            dst = output + (chunk + i) * 2
            if addends is None:
                x, y, z, w = local_ld_128(src, mask)
                local_st_128(dst, x, y, z, w, mask)
                local_st_128(src, -1, -1, -1, -1, mask)
            else:
                _lamport_copy(src, dst, mask)
            block += stride
        sync_threads()
        chunk += slot_vecs
        # The next publication acknowledges consumption of the current slot.
        slot = tl.where(slot == 2, 0, slot + 1)
    tl.store(counter, slot)


def nvidia_create_rsag_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_tokens: int,
    hidden_size: int,
    device: torch.device = None,
) -> TritonRSAGState:
    from tokenspeed_kernel.workspace import persistent_workspace_region

    assert (
        type(group) == dist.ProcessGroup
    ), f"Expected dist.ProcessGroup, got {type(group)}"
    device = device or torch.device(f"cuda:{torch.cuda.current_device()}")
    # One 32-bit signal per sender per CTA. RS and AG share the signal pad.
    pad_bytes = max(_RSAG_MAX_BLOCKS, _RSAG_TOKEN_ALL_GATHER_BLOCKS) * group.size() * 4
    if hasattr(symm_mem, "set_signal_pad_size"):
        symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))
    free_gpu_memory_begin = _get_available_gpu_memory(torch.cuda.current_device())
    # Allocate outside inference_mode so the persistent comm buffer is not
    # an inference tensor; this class is often lazily constructed during
    # forward (which runs under @maybe_inference_mode). Pair with no_grad
    # so we don't accidentally re-enable autograd just to escape inference.
    elements = max_tokens * hidden_size
    rs_elements = (elements + 7) // 8 * 8
    # An eighth of the workspace, at least 2 MiB: a gather takes at most 8 barrier rounds.
    slot_vecs = min(
        rs_elements // 8, max(_AG_SLOT_BYTES // 16, triton.cdiv(rs_elements // 8, 8))
    )
    control_words = _RSAG_TOKEN_ALL_GATHER_BLOCKS
    with torch.inference_mode(False), torch.no_grad():
        storage = symm_mem.empty(
            (rs_elements + control_words * 4 + 3 * slot_vecs * 8,),
            dtype=torch.bfloat16,
            device=device,
        )
        comm_buff = storage[:elements].view(max_tokens, hidden_size)
        mailbox = storage[rs_elements:].view(torch.int64)
        mailbox[:-control_words].fill_(-1)
        mailbox[-control_words:].zero_()
    free_gpu_memory_after = _get_available_gpu_memory(torch.cuda.current_device())
    logger.info(
        f"Custom Triton RSAG symmetric-memory buffer allocated: {free_gpu_memory_begin - free_gpu_memory_after} GB"
    )
    # Rendezvous retains peer pointer tables in the Torch allocator.
    with persistent_workspace_region():
        handle = symm_mem.rendezvous(comm_buff, group=group)
    # On Torch 2.9 the fixed signal pad must at least fit the RS grid.
    min_pad_bytes = _RSAG_MAX_BLOCKS * group.size() * 4
    if handle.signal_pad_size < min_pad_bytes:
        raise RuntimeError(
            f"RSAG requires {min_pad_bytes} signal-pad bytes, "
            f"but Torch allocated {handle.signal_pad_size}"
        )
    # A peer's first multicast must follow every rank's mailbox initialization.
    handle.barrier(channel=0)
    return TritonRSAGState(
        group=group,
        rank_in_group=rank_in_group,
        world_size=group.size(),
        device=device,
        max_token_num=max_tokens,
        hidden_dim=hidden_size,
        comm_buff=comm_buff,
        symm_mem_hdl=None,
        ag_mailbox=mailbox,
        ag_slot_vecs=slot_vecs,
    )


def nvidia_rsag_multimem_reduce_scatter(
    state: TritonRSAGState,
    output: torch.Tensor,
    local_num_tokens: int,
    local_token_offset: int,
    num_blocks: int | None,
) -> None:
    num_elts = local_num_tokens * state.hidden_dim
    if local_num_tokens > 0:
        assert (
            output.is_contiguous()
            and output.data_ptr() % 16 == 0
            and output.numel() >= num_elts
        ), (
            f"output must be contiguous, 16B-aligned, and hold at least "
            f"{num_elts} elements, got ptr={output.data_ptr()}, numel={output.numel()}"
        )
    num_blocks, block_size, num_warps, numel_per_thread = nvidia_rsag_get_launch_config(
        num_elts, num_blocks=num_blocks
    )
    symm_mem_hdl = symm_mem.rendezvous(state.comm_buff, group=state.group)
    assert state.rank_in_group == symm_mem_hdl.rank, "Mismatched rank id"
    grid = (num_blocks, 1, 1)
    enable_pdl = pdl_enabled()
    nvidia_rsag_reduce_scatter_kernel[grid](
        output_ptr=output,
        multicast_ptr=symm_mem_hdl.multicast_ptr,
        signal_pad_ptr=symm_mem_hdl.signal_pad_ptrs_dev,
        numel=local_num_tokens * state.hidden_dim,
        offset=local_token_offset * state.hidden_dim,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


def nvidia_rsag_multimem_all_gather(
    state: TritonRSAGState,
    input_tensor: torch.Tensor,
    output: torch.Tensor,
    local_num_tokens: int,
    local_token_offset: int,
    addends: tuple[torch.Tensor, torch.Tensor] | None,
) -> None:
    hidden_dim = input_tensor.shape[-1]
    num_elts = local_num_tokens * hidden_dim
    if local_num_tokens > 0:
        for tensor in (input_tensor, *(addends or ())):
            assert (
                tensor.dtype == torch.bfloat16
                and tensor.is_contiguous()
                and tensor.data_ptr() % 16 == 0
                and tensor.numel() == num_elts
            ), f"all-gather requires {num_elts} contiguous, 16B-aligned BF16 elements"
    block_size = _RSAG_BLOCK_THREADS
    numel_per_thread = _RSAG_NUMEL_PER_THREAD
    assert num_elts % numel_per_thread == 0, "all-gather requires 16B vectors"
    symm_mem_hdl = symm_mem.rendezvous(state.comm_buff, group=state.group)
    assert state.rank_in_group == symm_mem_hdl.rank, "Mismatched rank id"
    max_blocks = symm_mem_hdl.signal_pad_size // (4 * state.world_size)
    grid = (min(_RSAG_TOKEN_ALL_GATHER_BLOCKS, max_blocks), 1, 1)
    # Ordinary AG can feed a consumer that preloads before its PDL wait.
    enable_pdl = addends is not None and pdl_enabled()
    mailbox = state.ag_mailbox
    mailbox_offset = mailbox.data_ptr() - state.comm_buff.data_ptr()
    nvidia_rsag_all_gather_kernel[grid](
        input_ptr=input_tensor,
        addends=addends,
        output_ptr=output,
        multicast_ptr=symm_mem_hdl.multicast_ptr + mailbox_offset,
        mailbox=mailbox,
        signal_pad_ptr=symm_mem_hdl.signal_pad_ptrs_dev,
        local_vecs=num_elts // numel_per_thread,
        offset_vecs=local_token_offset * hidden_dim // numel_per_thread,
        total_vecs=output.numel() // numel_per_thread,
        slot_vecs=state.ag_slot_vecs,
        BLOCK_SIZE=block_size,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        ENABLE_PDL=enable_pdl,
        num_warps=block_size // 32,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


# CTAs of the one-kernel multimem all-reduce. On 8 GB300s over two nodes a
# [8192, 7168] BF16 sum took 291 us at 8 CTAs and 260 us at 16 to 32.
_MULTIMEM_ALL_REDUCE_MAX_BLOCKS = 32


@triton.jit
def nvidia_multimem_all_reduce_kernel(
    multicast_ptr,
    signal_pad_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
) -> None:
    blockwise_barrier(signal_pad_ptr, None, RANK, WORLD_SIZE, sem="relaxed")
    sync_threads()

    # Each rank sums one contiguous share of the 16-byte vectors in the switch
    # and stores the sum to every rank's copy.
    vectors = numel // NUMEL_PER_THREAD
    share = tl.cdiv(vectors, WORLD_SIZE)
    end = tl.minimum((RANK + 1) * share, vectors)
    tid = get_flat_tid()
    block_start = RANK * share + tl.program_id(axis=0) * BLOCK_SIZE
    while block_start < end:
        vector = block_start + tid
        mask = vector < end
        ptr = multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64)) + vector * 2
        x, y, z, w = multimem_ld_reduce_128(ptr, mask)
        multimem_st_128(ptr, x, y, z, w, mask)
        block_start += tl.num_programs(axis=0) * BLOCK_SIZE

    sync_threads()
    blockwise_barrier(signal_pad_ptr, None, RANK, WORLD_SIZE, sem="acq_rel")


def nvidia_multimem_all_reduce(
    multicast_ptr: int,
    signal_pad_ptrs_dev: torch.Tensor,
    signal_pad_size: int,
    numel: int,
    rank: int,
    world_size: int,
) -> None:
    """Sum ``numel`` BF16 elements at ``multicast_ptr`` over every rank, in place.

    Args:
        multicast_ptr: Multicast address of the first element; 16-byte aligned.
        signal_pad_ptrs_dev: The symmetric handle's device array of signal pads.
        signal_pad_size: Bytes in each rank's signal pad.
        numel: Elements to sum, a multiple of 8, the same on every rank.
        rank: This rank in the symmetric handle's group.
        world_size: Ranks in that group.
    """
    num_blocks, block_size, num_warps, numel_per_thread = nvidia_rsag_get_launch_config(
        numel
    )
    share = triton.cdiv(numel // numel_per_thread, world_size)
    num_blocks = max(
        1, min(_MULTIMEM_ALL_REDUCE_MAX_BLOCKS, triton.cdiv(share, block_size))
    )
    # Each CTA's barrier takes one 32-bit slot per rank of every pad.
    if num_blocks * world_size * 4 > signal_pad_size:
        raise RuntimeError(
            f"multimem all-reduce needs {num_blocks * world_size * 4} signal-pad "
            f"bytes, but the handle has {signal_pad_size}"
        )
    nvidia_multimem_all_reduce_kernel[(num_blocks, 1, 1)](
        multicast_ptr=multicast_ptr,
        signal_pad_ptr=signal_pad_ptrs_dev,
        numel=numel,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=rank,
        WORLD_SIZE=world_size,
        num_warps=num_warps,
    )


def nvidia_rsag_reduce_scatter(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    tp_num_tokens: int = None,
    token_list_in_group: List[int] = None,
) -> torch.Tensor:
    assert (
        tp_num_tokens is not None or token_list_in_group is not None
    ), "Either tp_num_tokens or token_list_in_group must be provided"
    if token_list_in_group is None:
        token_list_in_group = rsag_get_token_dist(state, tp_num_tokens)
    assert hidden_states.dtype == torch.bfloat16, "Only bfloat16 is supported for now"
    total_num_tokens, local_num_tokens, local_token_offset = rsag_get_context(
        state, token_list_in_group
    )
    assert (hidden_states.shape[0] == total_num_tokens) and (
        hidden_states.shape[-1] == state.hidden_dim
    ), f"Mismatched shape, {hidden_states.shape[0]=} != {total_num_tokens=} or {hidden_states.shape[-1]=} != {state.hidden_dim=} {hidden_states.shape=}"
    if (
        hidden_states.data_ptr() != state.comm_buff.data_ptr()
        or not hidden_states.is_contiguous()
    ):
        state.comm_buff[:total_num_tokens, :].copy_(hidden_states)
    num_blocks = nvidia_rsag_reduce_scatter_num_blocks(
        token_list_in_group, state.hidden_dim
    )
    output = torch.empty(
        (local_num_tokens, state.hidden_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    nvidia_rsag_multimem_reduce_scatter(
        state, output, local_num_tokens, local_token_offset, num_blocks=num_blocks
    )
    return output


def nvidia_rsag_all_gather(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    tp_num_tokens: int = None,
    token_list_in_group: List[int] = None,
    *,
    addends: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    assert (
        tp_num_tokens is not None or token_list_in_group is not None
    ), "Either tp_num_tokens or token_list_in_group must be provided"
    if token_list_in_group is None:
        token_list_in_group = rsag_get_token_dist(state, tp_num_tokens)
    assert hidden_states.dtype == torch.bfloat16, "Only bfloat16 is supported for now"
    total_num_tokens, local_num_tokens, local_token_offset = rsag_get_context(
        state, token_list_in_group
    )
    assert (hidden_states.shape[0] == local_num_tokens) and (
        hidden_states.shape[-1] <= state.hidden_dim
    ), f"{hidden_states.shape=}|{local_num_tokens=}|{hidden_states.device=} Mismatched shape"
    output = hidden_states.new_empty((total_num_tokens, hidden_states.shape[-1]))
    nvidia_rsag_multimem_all_gather(
        state, hidden_states, output, local_num_tokens, local_token_offset, addends
    )
    return output


# ------------------------------------------------------------------------------
# Row reduce-scatter
# ------------------------------------------------------------------------------


def _row_tiles(width: int) -> tuple[int, int]:
    """Power-of-two tiles that cover ``width`` with the fewest masked lanes."""
    low = 1 << (width.bit_length() - 1)
    if low == width:
        return width // 2, width // 2
    return low, triton.next_power_of_2(width - low)


@triton.jit(do_not_specialize=["num_rows"])
def _row_reduce_kernel(
    buffer_ptrs,  # int64 [world]: every rank's partial buffer, in rank order
    rows_ptr,  # int32 [num_rows]
    out_ptr,  # [rows, n_cols] BF16
    num_rows,
    n_cols: tl.constexpr,
    BLOCK0: tl.constexpr,
    BLOCK1: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    """One program per listed row: the ranks' BF16 partials of the row added
    in FP32 rank order from +0.0 and rounded once."""
    row = tl.load(rows_ptr + tl.program_id(0)).to(tl.int64)
    col0 = tl.arange(0, BLOCK0)
    col1 = BLOCK0 + tl.arange(0, BLOCK1)
    mask0 = col0 < n_cols
    mask1 = col1 < n_cols
    acc0 = tl.zeros([BLOCK0], tl.float32)
    acc1 = tl.zeros([BLOCK1], tl.float32)
    for k in tl.static_range(WORLD_SIZE):
        base = tl.load(buffer_ptrs + k).to(tl.pointer_type(tl.bfloat16)) + row * n_cols
        acc0 += tl.load(base + col0, mask=mask0, other=0.0).to(tl.float32)
        acc1 += tl.load(base + col1, mask=mask1, other=0.0).to(tl.float32)
    out_ptr += row * n_cols
    tl.store(out_ptr + col0, acc0.to(tl.bfloat16), mask=mask0)
    tl.store(out_ptr + col1, acc1.to(tl.bfloat16), mask=mask1)


_ROW_REDUCE_BUFFER_PTRS: dict[int, torch.Tensor] = {}


def row_reduce_scatter(
    state: TritonRSAGState, rows: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Sum chosen rows of every rank's partial into ``out``.

    Each rank first writes its BF16 ``[T, H]`` partial into
    ``state.comm_buff[:T]``. A barrier over the group makes every partial
    visible; then this rank adds row ``r`` of each rank's buffer in FP32 rank
    order from +0.0, rounds once and stores it to ``out[r]`` for every ``r``
    in ``rows``. Other rows of ``out`` are not written. A rank must not
    overwrite its buffer again until every rank has finished reading it (a
    later group barrier orders that).

    Args:
        state: Triton RS/AG state of the group (its buffer holds the partials).
        rows: Contiguous int32 row indices below ``T``; any subset, any order.
        out: Contiguous BF16 ``[T, H]`` destination, ``H`` the state's width.

    Returns:
        ``out``.
    """
    rows_total, hidden = out.shape
    if (
        out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or hidden != state.hidden_dim
        or rows_total > state.max_token_num
    ):
        raise ValueError("row reduce-scatter writes contiguous BF16 [T, H] rows")
    if rows.dtype != torch.int32 or not rows.is_contiguous():
        raise ValueError("rows must be contiguous int32 indices")
    handle = symm_mem.rendezvous(state.comm_buff, group=state.group)
    handle.barrier(channel=0)
    key = state.comm_buff.data_ptr()
    if key not in _ROW_REDUCE_BUFFER_PTRS:
        _ROW_REDUCE_BUFFER_PTRS[key] = torch.tensor(
            handle.buffer_ptrs, dtype=torch.int64, device=out.device
        )
    if rows.numel() == 0:
        return out
    block0, block1 = _row_tiles(hidden)
    _row_reduce_kernel[(rows.numel(),)](
        _ROW_REDUCE_BUFFER_PTRS[key],
        rows,
        out,
        rows.numel(),
        n_cols=hidden,
        BLOCK0=block0,
        BLOCK1=block1,
        WORLD_SIZE=state.world_size,
        num_warps=8,
    )
    return out


class MulticastRows:
    """A symmetric BF16 buffer that every rank of a group receives.

    A rank stores its rows through :meth:`multicast` (stores reach every
    rank's copy), :meth:`barrier` waits until every rank's stores have
    landed, and :meth:`local` reads this rank's copy. Views of one shape are
    contiguous prefixes of the buffer. Creation rendezvouses the group (every
    rank must build it, outside graph capture) and needs multicast memory.
    """

    def __init__(
        self, group: dist.ProcessGroup, numel: int, device: torch.device
    ) -> None:
        from tokenspeed_kernel.ops.moe._cute_dsl.multicast_view import (
            bf16_tensor_on_pointer,
        )

        with torch.inference_mode(False), torch.no_grad():
            self._buffer = symm_mem.empty((numel,), dtype=torch.bfloat16, device=device)
        self._handle = symm_mem.rendezvous(self._buffer, group=group)
        if not self._handle.multicast_ptr:
            raise RuntimeError("multicast rows need multicast memory over the group")
        self._multicast = bf16_tensor_on_pointer(
            self._handle.multicast_ptr, (numel,), (1,), self._buffer.device.index
        )

    def local(self, shape: tuple[int, ...]) -> torch.Tensor:
        """This rank's copy, viewed as a contiguous ``shape``."""
        return self._buffer[: math.prod(shape)].view(shape)

    def multicast(self, shape: tuple[int, ...]) -> torch.Tensor:
        """The multicast view of the same elements (stores reach every rank)."""
        return self._multicast[: math.prod(shape)].view(shape)

    def barrier(self) -> None:
        """Wait until every rank has reached this point in stream order."""
        self._handle.barrier(channel=0)


# ------------------------------------------------------------------------------
# AMD Triton RS/AG
# ------------------------------------------------------------------------------


_AMD_RSAG_BLOCK_SIZE = 1024
# Semantics of every rank's symmetric signal
#   0: reusable cross-rank barrier signal
#      - rank zero: arrival count
#      - other ranks: release flag
#   1: local payload-subgroup completion count
#   2: reduce-scatter entry state (idle/elected/ready)
_AMD_RSAG_SIGNAL_WORDS = 3


@triton.jit
def _amd_rsag_cross_rank_barrier(
    signal_pad_ptrs_dev,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BARRIER_PEER_LANES: tl.constexpr,
):
    """Reusable centralized barrier for one subgroup per rank.

    Rank zero clears its arrival count before releasing the other ranks. Every
    non-root rank clears its release flag before publishing its next arrival.
    That next arrival therefore acknowledges consumption of the prior release,
    so one signal per rank can be reused without an alternating slot.
    """
    signal_ptrs = signal_pad_ptrs_dev.to(tl.pointer_type(tl.uint64))
    local_signal = tl.load(signal_ptrs + RANK).to(tl.pointer_type(tl.uint32))

    if RANK == 0:
        tl.atomic_poll(
            local_signal,
            WORLD_SIZE - 1,
            sem="acquire",
            scope="sys",
        )
        tl.atomic_xchg(
            local_signal,
            0,
            sem="relaxed",
            scope="sys",
        )

        peer_ids = tl.arange(0, BARRIER_PEER_LANES)
        peer_mask = (peer_ids > 0) & (peer_ids < WORLD_SIZE)
        remote_signals = tl.load(
            signal_ptrs + peer_ids,
            mask=peer_mask,
            other=0,
        ).to(tl.pointer_type(tl.uint32))
        tl.atomic_xchg(
            remote_signals,
            1,
            mask=peer_mask,
            sem="release",
            scope="sys",
        )
    else:
        root_signal = tl.load(signal_ptrs).to(tl.pointer_type(tl.uint32))
        tl.atomic_add(
            root_signal,
            1,
            sem="release",
            scope="sys",
        )
        tl.atomic_poll(local_signal, 1, sem="acquire", scope="sys")
        tl.atomic_xchg(
            local_signal,
            0,
            sem="relaxed",
            scope="sys",
        )


@triton.jit
def _amd_rsag_reduce_scatter_entry(
    signal_pad_ptrs_dev,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BARRIER_PEER_LANES: tl.constexpr,
):
    """Open a rank-local gate after one subgroup completes the RS entry barrier.

    Entry state is a reusable rank-local gate: idle means no leader, elected
    means one resident subgroup is inside the cross-rank barrier, and ready
    releases all current or late-starting payload subgroups. Ready remains set
    until the final payload subgroup completes the reduce-scatter exit barrier.
    """
    signal_ptrs = signal_pad_ptrs_dev.to(tl.pointer_type(tl.uint64))
    local_signal = tl.load(signal_ptrs + RANK).to(tl.pointer_type(tl.uint32))
    entry_state_offset: tl.constexpr = 2
    entry_elected: tl.constexpr = 1
    entry_ready: tl.constexpr = 2
    entry_state = local_signal + entry_state_offset

    if tl.num_programs(0) == 1:
        # The only subgroup is both entry leader and payload worker, so it needs
        # no local election or ready-state publication.
        _amd_rsag_cross_rank_barrier(
            signal_pad_ptrs_dev,
            RANK,
            WORLD_SIZE,
            BARRIER_PEER_LANES,
        )
    else:
        # Whichever subgroup starts first becomes the rank leader. This avoids
        # relying on program-id scheduling: a leader is resident before any
        # other subgroup can observe elected and wait. The leader orders the
        # preceding stream-local copy against every peer, release-publishes
        # ready. Every current or late-starting payload subgroup acquire-polls
        # that state before reading remote buffers.
        old_state = tl.atomic_cas(
            entry_state,
            0,
            entry_elected,
            sem="relaxed",
            scope="gpu",
        )
        if old_state == 0:
            _amd_rsag_cross_rank_barrier(
                signal_pad_ptrs_dev,
                RANK,
                WORLD_SIZE,
                BARRIER_PEER_LANES,
            )
            tl.atomic_xchg(
                entry_state,
                entry_ready,
                sem="release",
                scope="gpu",
            )
        else:
            tl.atomic_poll(
                entry_state,
                entry_ready,
                sem="acquire",
                scope="gpu",
            )


@triton.jit
def _amd_rsag_complete_grid(
    signal_pad_ptrs_dev,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BARRIER_PEER_LANES: tl.constexpr,
    RESET_ENTRY_STATE: tl.constexpr,
):
    """Elect the last local subgroup to perform the completion barrier.

    RESET_ENTRY_STATE is true for reduce-scatter, whose entry gate must remain
    ready until every local payload subgroup has finished. All-gather never uses
    the entry gate and passes false.
    """
    signal_ptrs = signal_pad_ptrs_dev.to(tl.pointer_type(tl.uint64))
    local_signal = tl.load(signal_ptrs + RANK).to(tl.pointer_type(tl.uint32))
    completion_count_offset: tl.constexpr = 1
    entry_state_offset: tl.constexpr = 2
    completion_count = local_signal + completion_count_offset
    # Every payload program contains exactly one subgroup, so program count is
    # also the number of independently publishing payload subgroups.
    num_subgroups = tl.num_programs(0)

    if num_subgroups == 1:
        _amd_rsag_cross_rank_barrier(
            signal_pad_ptrs_dev,
            RANK,
            WORLD_SIZE,
            BARRIER_PEER_LANES,
        )
        if RESET_ENTRY_STATE:
            entry_state = local_signal + entry_state_offset
            tl.atomic_xchg(
                entry_state,
                0,
                sem="relaxed",
                scope="gpu",
            )
    else:
        # Each subgroup's system-release increment publishes all peer-memory
        # accesses from its one-subgroup payload program. The final subgroup's
        # acquire reads the RMW release sequence and can only arrive after every
        # local subgroup has completed. It is therefore safe for that already-
        # resident subgroup to wait for the leaders on other ranks; non-final
        # subgroups exit without cross-rank waiting.
        old_count = tl.atomic_add(
            completion_count,
            1,
            sem="acq_rel",
            scope="sys",
        )
        if old_count == num_subgroups - 1:
            _amd_rsag_cross_rank_barrier(
                signal_pad_ptrs_dev,
                RANK,
                WORLD_SIZE,
                BARRIER_PEER_LANES,
            )
            tl.atomic_xchg(completion_count, 0, sem="relaxed", scope="gpu")
            if RESET_ENTRY_STATE:
                entry_state = local_signal + entry_state_offset
                tl.atomic_xchg(
                    entry_state,
                    0,
                    sem="relaxed",
                    scope="gpu",
                )


@triton.jit
def amd_rsag_all_gather_kernel(
    input_ptr,
    buffer_ptrs_dev,
    signal_pad_ptrs_dev,
    local_numel,
    global_offset,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BARRIER_PEER_LANES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    tile_offsets = tl.arange(0, BLOCK_SIZE)
    buffer_ptrs = buffer_ptrs_dev.to(tl.pointer_type(tl.uint64))

    # The element count and offset follow each batch's token split, so they
    # are runtime values; the offset advances each peer's base in int64.
    slice_offset = global_offset.to(tl.int64)
    for tile_start in range(
        pid * BLOCK_SIZE,
        local_numel,
        num_programs * BLOCK_SIZE,
    ):
        offsets = tile_start + tile_offsets
        mask = offsets < local_numel
        vals = tl.load(input_ptr + offsets, mask=mask, other=0.0)

        for peer in tl.static_range(0, WORLD_SIZE):
            peer_base = tl.load(buffer_ptrs + peer).to(tl.pointer_type(tl.bfloat16))
            tl.store(peer_base + slice_offset + offsets, vals, mask=mask)

    _amd_rsag_complete_grid(
        signal_pad_ptrs_dev,
        RANK,
        WORLD_SIZE,
        BARRIER_PEER_LANES,
        RESET_ENTRY_STATE=False,
    )


@triton.jit
def amd_rsag_reduce_scatter_kernel(
    buffer_ptrs_dev,
    signal_pad_ptrs_dev,
    output_ptr,
    local_numel,
    global_offset,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BARRIER_PEER_LANES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    _amd_rsag_reduce_scatter_entry(
        signal_pad_ptrs_dev,
        RANK,
        WORLD_SIZE,
        BARRIER_PEER_LANES,
    )

    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    tile_offsets = tl.arange(0, BLOCK_SIZE)
    buffer_ptrs = buffer_ptrs_dev.to(tl.pointer_type(tl.uint64))

    slice_offset = global_offset.to(tl.int64)
    for tile_start in range(
        pid * BLOCK_SIZE,
        local_numel,
        num_programs * BLOCK_SIZE,
    ):
        offsets = tile_start + tile_offsets
        mask = offsets < local_numel
        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        for peer in tl.static_range(0, WORLD_SIZE):
            peer_base = tl.load(buffer_ptrs + peer).to(tl.pointer_type(tl.bfloat16))
            acc += tl.load(
                peer_base + slice_offset + offsets,
                mask=mask,
                other=0.0,
            ).to(tl.float32)

        tl.store(output_ptr + offsets, acc, mask=mask)

    _amd_rsag_complete_grid(
        signal_pad_ptrs_dev,
        RANK,
        WORLD_SIZE,
        BARRIER_PEER_LANES,
        RESET_ENTRY_STATE=True,
    )


def amd_rsag_num_blocks(local_numel: int, device: torch.device) -> int:
    """Choose a rank-local persistent grid; one subgroup remains for empty ranks."""
    payload_blocks = triton.cdiv(local_numel, _AMD_RSAG_BLOCK_SIZE)
    compute_units = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(payload_blocks, compute_units))


def amd_create_rsag_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_tokens: int,
    hidden_size: int,
    device: torch.device = None,
) -> TritonRSAGState:
    assert (
        type(group) == dist.ProcessGroup
    ), f"Expected dist.ProcessGroup, got {type(group)}"
    device = device or torch.device(f"cuda:{torch.cuda.current_device()}")
    # The kernels step through a rank's slice with int32 tile offsets (only
    # the slice's start is int64), so the buffer, plus one tile past its end,
    # must stay within int32 elements.
    assert max_tokens * hidden_size + _AMD_RSAG_BLOCK_SIZE <= 2**31 - 1, (
        f"AMD RS/AG buffer of {max_tokens} x {hidden_size} elements exceeds "
        "int32 offsets"
    )
    world_size = group.size()
    pad_bytes = _AMD_RSAG_SIGNAL_WORDS * 4
    symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))

    free_gpu_memory_begin = _get_available_gpu_memory(torch.cuda.current_device())
    # Allocate outside inference_mode so the persistent comm buffer is not
    # an inference tensor; this class is often lazily constructed during
    # forward (which runs under @maybe_inference_mode).
    comm_buff, symm_mem_hdl = _alloc_symm(
        (max_tokens, hidden_size), torch.bfloat16, device, group
    )
    free_gpu_memory_after = _get_available_gpu_memory(torch.cuda.current_device())
    logger.info(
        f"Custom Triton RSAG AMD symmetric-memory buffer allocated: {free_gpu_memory_begin - free_gpu_memory_after} GB"
    )
    assert rank_in_group == symm_mem_hdl.rank, "Mismatched rank id"
    return TritonRSAGState(
        group=group,
        rank_in_group=rank_in_group,
        world_size=world_size,
        device=device,
        max_token_num=max_tokens,
        hidden_dim=hidden_size,
        comm_buff=comm_buff,
        symm_mem_hdl=symm_mem_hdl,
    )


def amd_rsag_reduce_scatter(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    tp_num_tokens: int = None,
    token_list_in_group: List[int] = None,
) -> torch.Tensor:
    assert (
        tp_num_tokens is not None or token_list_in_group is not None
    ), "Either tp_num_tokens or token_list_in_group must be provided"
    if token_list_in_group is None:
        token_list_in_group = rsag_get_token_dist(state, tp_num_tokens)
    assert hidden_states.dtype == torch.bfloat16, "Only bfloat16 is supported for now"
    total_num_tokens, local_num_tokens, local_token_offset = rsag_get_context(
        state, token_list_in_group
    )
    assert (hidden_states.shape[0] == total_num_tokens) and (
        hidden_states.shape[-1] == state.hidden_dim
    ), f"Mismatched shape, {hidden_states.shape[0]=} != {total_num_tokens=} or {hidden_states.shape[-1]=} != {state.hidden_dim=} {hidden_states.shape=}"

    local_numel = local_num_tokens * state.hidden_dim
    global_offset = local_token_offset * state.hidden_dim
    state.comm_buff[:total_num_tokens, :].copy_(hidden_states)
    output = torch.empty(
        (local_num_tokens, state.hidden_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    grid = (amd_rsag_num_blocks(local_numel, state.device),)
    amd_rsag_reduce_scatter_kernel[grid](
        state.symm_mem_hdl.buffer_ptrs_dev,
        state.symm_mem_hdl.signal_pad_ptrs_dev,
        output,
        local_numel,
        global_offset,
        RANK=state.symm_mem_hdl.rank,
        WORLD_SIZE=state.symm_mem_hdl.world_size,
        BARRIER_PEER_LANES=triton.next_power_of_2(state.symm_mem_hdl.world_size),
        BLOCK_SIZE=_AMD_RSAG_BLOCK_SIZE,
        num_warps=1,
    )
    return output


def amd_rsag_all_gather(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    tp_num_tokens: int = None,
    token_list_in_group: List[int] = None,
) -> torch.Tensor:
    assert (
        tp_num_tokens is not None or token_list_in_group is not None
    ), "Either tp_num_tokens or token_list_in_group must be provided"
    if token_list_in_group is None:
        token_list_in_group = rsag_get_token_dist(state, tp_num_tokens)
    assert hidden_states.dtype == torch.bfloat16, "Only bfloat16 is supported for now"

    hidden_size_bak, comm_buff_bak = rsag_resize_hidden_if_needed(
        state, hidden_states.shape[-1]
    )
    try:
        total_num_tokens, local_num_tokens, local_token_offset = rsag_get_context(
            state, token_list_in_group
        )
        assert (hidden_states.shape[0] == local_num_tokens) and (
            hidden_states.shape[-1] <= state.hidden_dim
        ), f"{hidden_states.shape=}|{local_num_tokens=}|{hidden_states.device=} Mismatched shape"
        if local_num_tokens > 0:
            assert (
                hidden_states.is_contiguous()
            ), "hidden_states must be contiguous for AMD RSAG all_gather"
        local_numel = local_num_tokens * state.hidden_dim
        global_offset = local_token_offset * state.hidden_dim
        grid = (amd_rsag_num_blocks(local_numel, state.device),)
        amd_rsag_all_gather_kernel[grid](
            hidden_states,
            state.symm_mem_hdl.buffer_ptrs_dev,
            state.symm_mem_hdl.signal_pad_ptrs_dev,
            local_numel,
            global_offset,
            RANK=state.symm_mem_hdl.rank,
            WORLD_SIZE=state.symm_mem_hdl.world_size,
            BARRIER_PEER_LANES=triton.next_power_of_2(state.symm_mem_hdl.world_size),
            BLOCK_SIZE=_AMD_RSAG_BLOCK_SIZE,
            num_warps=1,
        )
        output = state.comm_buff[:total_num_tokens, :]
        return output.clone()
    finally:
        rsag_restore_hidden(state, hidden_size_bak, comm_buff_bak)


# ------------------------------------------------------------------------------
# AMD Triton All-Reduce
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# AMD Triton All-Reduce + RMSNorm
# ------------------------------------------------------------------------------


@triton.jit
def amd_allreduce_residual_rmsnorm_kernel(
    buffer_ptrs_dev,
    signal_pad_ptrs_dev,
    residual_ptr,
    weight_ptr,
    norm_out_ptr,
    residual_out_ptr,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    symm_mem_barrier(signal_pad_ptrs_dev, row, RANK, WORLD_SIZE)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < HIDDEN_SIZE
    row_offsets = row * HIDDEN_SIZE + offsets
    buffer_ptrs = buffer_ptrs_dev.to(tl.pointer_type(tl.uint64))
    reduced = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for peer in tl.static_range(0, WORLD_SIZE):
        peer_base = tl.load(buffer_ptrs + peer).to(tl.pointer_type(tl.bfloat16))
        reduced += tl.load(peer_base + row_offsets, mask=mask, other=0.0).to(tl.float32)

    residual = tl.load(residual_ptr + row_offsets, mask=mask, other=0.0).to(tl.float32)
    residual_out = reduced + residual
    tl.store(residual_out_ptr + row_offsets, residual_out, mask=mask)

    variance = tl.sum(residual_out * residual_out, axis=0) / HIDDEN_SIZE
    scale = tl.rsqrt(variance + EPS)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(norm_out_ptr + row_offsets, residual_out * scale * weight, mask=mask)

    symm_mem_barrier(signal_pad_ptrs_dev, row, RANK, WORLD_SIZE)


def create_allreduce_residual_rmsnorm_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_token_num: int,
    hidden_dim: int,
    device: torch.device = None,
) -> TritonRSAGState:
    assert (
        type(group) == dist.ProcessGroup
    ), f"Expected dist.ProcessGroup, got {type(group)}"
    device = device or torch.device(f"cuda:{torch.cuda.current_device()}")
    world_size = group.size()
    comm_buff = None
    symm_mem_hdl = None

    platform = current_platform()
    if platform.is_amd:
        pad_bytes = max_token_num * world_size * 4
        symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))
        free_gpu_memory_begin = _get_available_gpu_memory(torch.cuda.current_device())
        comm_buff = symm_mem.empty(
            (max_token_num, hidden_dim), dtype=torch.bfloat16, device=device
        )
        symm_mem_hdl = symm_mem.rendezvous(comm_buff, group=group)
        free_gpu_memory_after = _get_available_gpu_memory(torch.cuda.current_device())
        logger.info(
            f"Triton AR+RMSNorm AMD symmetric-memory buffer allocated: {free_gpu_memory_begin - free_gpu_memory_after} GB"
        )
        assert rank_in_group == symm_mem_hdl.rank, "Mismatched rank id"
    else:
        assert platform.is_nvidia, f"Unsupported platform: {platform}"

    return TritonRSAGState(
        group=group,
        rank_in_group=rank_in_group,
        world_size=world_size,
        device=device,
        max_token_num=max_token_num,
        hidden_dim=hidden_dim,
        comm_buff=comm_buff,
        symm_mem_hdl=symm_mem_hdl,
    )


def allreduce_residual_rmsnorm_get_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_token_num: int,
    hidden_dim: int,
    device: torch.device = None,
) -> TritonRSAGState:
    key = (id(group), max_token_num, hidden_dim)
    state = allreduce_residual_rmsnorm_states.get(key)
    if state is None:
        state = create_allreduce_residual_rmsnorm_state(
            group=group,
            rank_in_group=rank_in_group,
            max_token_num=max_token_num,
            hidden_dim=hidden_dim,
            device=device,
        )
        allreduce_residual_rmsnorm_states[key] = state
    return state


def allreduce_residual_rmsnorm_can_run(
    state: TritonRSAGState,
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    platform = current_platform()
    return (
        platform.is_amd
        and state.symm_mem_hdl is not None
        and input_tensor.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and input_tensor.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
        and input_tensor.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and input_tensor.shape == residual.shape
        and input_tensor.dim() == 2
        and input_tensor.shape[0] <= state.max_token_num
        and input_tensor.shape[1] == state.hidden_dim
        and weight.shape[0] == state.hidden_dim
        and state.world_size > 1
    )


def symm_allreduce_residual_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    group: dist.ProcessGroup,
    eps: float = 1e-6,
    max_token_num: int = 2048,
    use_oneshot: bool | None = None,
    trigger_completion_at_end: bool = False,
    fp32_acc: bool = False,
    block_quant_fp8: bool = False,
    residual_reduce_scattered: bool = False,
    has_partial_norm_out: bool = False,
    max_sm_to_use: int | None = None,
    launch_with_pdl: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
    platform = current_platform()
    if platform.is_amd:
        if (
            block_quant_fp8
            or residual_reduce_scattered
            or has_partial_norm_out
            or input_tensor.dim() != 2
            or residual is None
        ):
            return None, None, None, None

        token_num, hidden_dim = input_tensor.shape

        state = allreduce_residual_rmsnorm_get_state(
            group=group,
            rank_in_group=rank,
            max_token_num=max_token_num,
            hidden_dim=hidden_dim,
            device=torch.device(f"cuda:{torch.cuda.current_device()}"),
        )
        if not allreduce_residual_rmsnorm_can_run(
            state, input_tensor, residual, weight
        ):
            return None, None, None, None

        state.comm_buff[:token_num, :].copy_(input_tensor)
        norm_out = torch.empty_like(input_tensor)
        residual_out = torch.empty_like(residual)
        amd_allreduce_residual_rmsnorm_kernel[(token_num,)](
            state.symm_mem_hdl.buffer_ptrs_dev,
            state.symm_mem_hdl.signal_pad_ptrs_dev,
            residual,
            weight,
            norm_out,
            residual_out,
            HIDDEN_SIZE=hidden_dim,
            EPS=eps,
            RANK=state.symm_mem_hdl.rank,
            WORLD_SIZE=state.symm_mem_hdl.world_size,
            BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
            num_warps=8,
        )
        return norm_out, residual_out, None, None
    else:
        assert platform.is_nvidia, f"Unsupported platform: {platform}"
        return None, None, None, None


# ------------------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------------------


def create_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_tokens: int,
    hidden_size: int,
    device: torch.device | None,
) -> TritonRSAGState:
    """Allocate fixed-capacity Triton reduce-scatter/all-gather storage.

    Args:
        group: Process group used by the collective.
        rank_in_group: This process's rank within ``group``.
        max_tokens: Maximum gathered token count.
        hidden_size: Hidden width of gathered rows.
        device: Allocation device, or the current CUDA/ROCm device.

    Returns:
        Persistent symmetric storage shared by sequential RS/AG calls.
    """
    assert (
        type(group) == dist.ProcessGroup
    ), f"Expected dist.ProcessGroup, got {type(group)}"
    assert max_tokens > 0, "max_tokens must be specified for RS/AG state"
    assert hidden_size > 0, "hidden_size must be specified for RS/AG state"
    platform = current_platform()
    if platform.is_amd:
        return amd_create_rsag_state(
            group=group,
            rank_in_group=rank_in_group,
            max_tokens=max_tokens,
            hidden_size=hidden_size,
            device=device,
        )
    assert platform.is_nvidia, f"Unsupported platform: {platform}"
    return nvidia_create_rsag_state(
        group=group,
        rank_in_group=rank_in_group,
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        device=device,
    )


def reduce_scatter(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    tp_num_tokens: int = None,
    token_list_in_group: List[int] = None,
) -> torch.Tensor:
    platform = current_platform()
    if platform.is_amd:
        return amd_rsag_reduce_scatter(
            state,
            hidden_states,
            tp_num_tokens=tp_num_tokens,
            token_list_in_group=token_list_in_group,
        )
    else:
        assert platform.is_nvidia, f"Unsupported platform: {platform}"
        return nvidia_rsag_reduce_scatter(
            state,
            hidden_states,
            tp_num_tokens=tp_num_tokens,
            token_list_in_group=token_list_in_group,
        )


def all_gather(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    tp_num_tokens: int = None,
    token_list_in_group: List[int] = None,
) -> torch.Tensor:
    platform = current_platform()
    if platform.is_amd:
        return amd_rsag_all_gather(
            state,
            hidden_states,
            tp_num_tokens=tp_num_tokens,
            token_list_in_group=token_list_in_group,
        )
    else:
        assert platform.is_nvidia, f"Unsupported platform: {platform}"
        return nvidia_rsag_all_gather(
            state,
            hidden_states,
            tp_num_tokens=tp_num_tokens,
            token_list_in_group=token_list_in_group,
        )


INNER_AG_NUMEL_PER_THREAD = 8


# The token count follows the batch: one binary for every count.
@triton.jit(do_not_specialize=["total_tokens"])
def nvidia_rsag_all_gather_kernel_inner(
    input_ptr,
    multicast_ptr,
    signal_pad_ptr,
    total_tokens,
    hidden_offset,
    LOCAL_HIDDEN: tl.constexpr,
    TOTAL_HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SKIP_ENTRY_SYNC: tl.constexpr,
) -> None:
    if SKIP_ENTRY_SYNC == 0:
        blockwise_barrier(signal_pad_ptr, None, RANK, WORLD_SIZE, sem="relaxed")
        sync_threads()

    chunks_per_row: tl.constexpr = LOCAL_HIDDEN // NUMEL_PER_THREAD
    total_hidden_chunks: tl.constexpr = TOTAL_HIDDEN // NUMEL_PER_THREAD
    hidden_offset_chunks = hidden_offset // NUMEL_PER_THREAD
    total_chunks = total_tokens * chunks_per_row

    pid = tl.program_id(axis=0)
    tid = get_flat_tid()
    block_start = pid * BLOCK_SIZE

    while block_start < total_chunks:
        chunk = block_start + tid
        mask = chunk < total_chunks
        row = chunk // chunks_per_row
        col_chunk = chunk % chunks_per_row

        in_ptr = input_ptr.to(tl.pointer_type(tl.uint64)) + chunk * 2
        out_chunk = row * total_hidden_chunks + hidden_offset_chunks + col_chunk
        out_ptr = (
            multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64)) + out_chunk * 2
        )
        x, y, z, w = local_ld_128(in_ptr, mask)
        multimem_st_128(out_ptr, x, y, z, w, mask)
        block_start += tl.num_programs(axis=0) * BLOCK_SIZE

    sync_threads()
    blockwise_barrier(signal_pad_ptr, None, RANK, WORLD_SIZE, sem="acq_rel")


def nvidia_rsag_multimem_all_gather_inner(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    total_tokens: int,
    local_hidden: int,
    hidden_offset: int,
    skip_entry_sync: bool,
) -> None:
    num_elts = total_tokens * local_hidden
    num_blocks, block_size, num_warps, numel_per_thread = nvidia_rsag_get_launch_config(
        num_elts
    )
    symm_mem_hdl = symm_mem.rendezvous(state.comm_buff, group=state.group)
    assert state.rank_in_group == symm_mem_hdl.rank, "Mismatched rank id"
    grid = (num_blocks, 1, 1)
    nvidia_rsag_all_gather_kernel_inner[grid](
        input_ptr=hidden_states,
        multicast_ptr=symm_mem_hdl.multicast_ptr,
        signal_pad_ptr=symm_mem_hdl.signal_pad_ptrs_dev,
        total_tokens=total_tokens,
        hidden_offset=hidden_offset,
        LOCAL_HIDDEN=local_hidden,
        TOTAL_HIDDEN=state.hidden_dim,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        SKIP_ENTRY_SYNC=1 if skip_entry_sync else 0,
        num_warps=num_warps,
    )


def nvidia_rsag_all_gather_inner(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    tp_hidden_dim: int = None,
    hidden_list_in_group: List[int] = None,
    skip_entry_sync: bool = False,
    safe: bool = True,
) -> torch.Tensor:
    assert (
        tp_hidden_dim is not None or hidden_list_in_group is not None
    ), "Either tp_hidden_dim or hidden_list_in_group must be provided"
    if hidden_list_in_group is None:
        # Strict even split: refuse to distribute remainder because 128-bit
        # multimem.st needs each per-rank slice to be a multiple of 8 bf16, and
        # remainder distribution would yield non-aligned widths.
        assert tp_hidden_dim % state.world_size == 0, (
            f"For automatic even hidden split, tp_hidden_dim ({tp_hidden_dim}) "
            f"must be divisible by world_size ({state.world_size}); otherwise "
            f"pass hidden_list_in_group explicitly."
        )
        hidden_list_in_group = [tp_hidden_dim // state.world_size] * state.world_size
    for r, h in enumerate(hidden_list_in_group):
        assert h > 0, (
            f"hidden_list_in_group[{r}]={h} must be > 0; a zero-width shard "
            f"would make the kernel's chunks_per_row constexpr collapse and "
            f"trigger a div-by-zero at JIT time while peers hang in the barrier"
        )
        assert h % INNER_AG_NUMEL_PER_THREAD == 0, (
            f"hidden_list_in_group[{r}]={h} must be a multiple of "
            f"{INNER_AG_NUMEL_PER_THREAD} bf16 (16-byte multimem.st alignment); "
            f"pad in the producer if needed"
        )
    total_hidden = sum(hidden_list_in_group)
    assert total_hidden <= state.hidden_dim, (
        f"The inner comm buffer is too narrow: {total_hidden=} is not <= "
        f"{state.hidden_dim=}"
    )
    local_hidden = hidden_list_in_group[state.rank_in_group]
    hidden_offset = sum(hidden_list_in_group[: state.rank_in_group])

    assert hidden_states.dtype == torch.bfloat16, "Only bfloat16 is supported"
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    # is_contiguous() does not imply 16-byte data_ptr alignment — e.g. a
    # contiguous slice of a larger tensor (outer[i] on a 3D tensor) can land
    # at a 2-byte offset. local_ld_128 in the kernel issues unaligned loads
    # in that case, so reject early.
    assert hidden_states.data_ptr() % 16 == 0, (
        f"hidden_states.data_ptr()={hex(hidden_states.data_ptr())} must be "
        f"16-byte aligned for 128-bit multimem.st loads; copy/contiguous "
        f"the input through a fresh allocation if needed"
    )
    assert state.hidden_dim % INNER_AG_NUMEL_PER_THREAD == 0, (
        f"state.hidden_dim={state.hidden_dim} must be a multiple of "
        f"{INNER_AG_NUMEL_PER_THREAD} bf16 (16-byte multimem.st row stride alignment)"
    )
    total_tokens, in_hidden = hidden_states.shape
    assert in_hidden == local_hidden, (
        f"input hidden ({in_hidden}) does not match this rank's "
        f"hidden_list_in_group[{state.rank_in_group}]={local_hidden}"
    )
    assert (
        total_tokens <= state.max_token_num
    ), f"{total_tokens=} exceeds {state.max_token_num=}"

    hidden_size_bak, comm_buff_bak = rsag_resize_hidden_if_needed(state, total_hidden)
    try:
        nvidia_rsag_multimem_all_gather_inner(
            state,
            hidden_states,
            total_tokens,
            local_hidden,
            hidden_offset,
            skip_entry_sync,
        )
        output = state.comm_buff[:total_tokens, :]
        return output.clone() if safe else output
    finally:
        rsag_restore_hidden(state, hidden_size_bak, comm_buff_bak)


def all_gather_inner(
    state: TritonRSAGState,
    hidden_states: torch.Tensor,
    tp_hidden_dim: int = None,
    hidden_list_in_group: List[int] = None,
    skip_entry_sync: bool = False,
    safe: bool = True,
) -> torch.Tensor:
    """Inner all-gather — NVIDIA-only, concatenates along the hidden dim.

    ``skip_entry_sync=True`` removes the entry CAS barrier via a compile-time
    constexpr. Safe only when the caller has externally guaranteed that *all
    ranks* have finished reading ``state.comm_buff`` before this call enters;
    otherwise a faster rank may multicast new data into a slower peer's
    comm-buf while that peer is still consuming the previous result (clone,
    matmul, etc.). An adjacent tokenspeed collective's acq_rel exit barrier
    is NOT sufficient on its own — it only synchronizes the end of the kernel,
    not the end of consumers queued after it. Typical safe patterns: an
    explicit ``dist.barrier`` since the last buffer read, or back-to-back
    skip-entry calls where the consumer is the next kernel's multimem store.
    """
    platform = current_platform()
    assert platform.is_nvidia, f"all_gather_inner only supports NVIDIA, got {platform}"
    return nvidia_rsag_all_gather_inner(
        state,
        hidden_states,
        tp_hidden_dim=tp_hidden_dim,
        hidden_list_in_group=hidden_list_in_group,
        skip_entry_sync=skip_entry_sync,
        safe=safe,
    )


@triton.jit
def _gather_mailbox_blocks_kernel(
    mailbox_ptr,
    out_ptr,
    sentinel_word: tl.constexpr,
    sentinel_half: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Dependents may launch now; their own wait still covers this grid's completion.
        tl.extra.cuda.gdc_launch_dependents()
    start = block * BLOCK_STRIDE + row * BLOCK_WIDTH
    offsets = tl.arange(0, BLOCK_WIDTH)
    source = mailbox_ptr.to(tl.pointer_type(tl.int16)) + start + offsets
    halves = tl.load(source, volatile=True)
    while tl.max((halves == sentinel_half).to(tl.int32), axis=0) != 0:
        halves = tl.load(source, volatile=True)
    destination = out_ptr.to(tl.pointer_type(tl.int16))
    tl.store(
        destination + row * (BLOCKS * BLOCK_WIDTH) + block * BLOCK_WIDTH + offsets,
        halves,
    )
    words = tl.arange(0, BLOCK_WIDTH // 2)
    tl.store(
        mailbox_ptr.to(tl.pointer_type(tl.int32)) + start // 2 + words,
        tl.full([BLOCK_WIDTH // 2], sentinel_word, tl.int32),
    )


def gather_mailbox_blocks(
    mailbox: torch.Tensor, sentinel: int, enable_pdl: bool
) -> torch.Tensor:
    """Gather a rank-major Lamport mailbox's rows as they arrive, re-arming what was read.

    Args:
        mailbox: BF16 ``[blocks, rows, block_width]`` view of each block's
            first rows, one block per producing rank; ``block_width`` is a
            power of two.
        sentinel: The 32-bit word the mailbox is armed with, whose 16-bit
            halves agree; each half is polled until it no longer holds it.
        enable_pdl: Enable NVIDIA programmatic dependent launch.

    Returns:
        BF16 ``[rows, blocks * block_width]``, each row its blocks' rows side
        by side.
    """
    blocks, rows, block_width = mailbox.shape
    if mailbox.dtype != torch.bfloat16 or block_width & (block_width - 1):
        raise ValueError("the mailbox must be BF16 blocks of a power-of-two width")
    if (
        mailbox.stride()[1:] != (block_width, 1)
        or mailbox.stride(0) < rows * block_width
    ):
        raise ValueError(
            "the mailbox must be the first rows of whole contiguous blocks"
        )
    if not 0 <= sentinel <= 0xFFFFFFFF or (sentinel & 0xFFFF) != (sentinel >> 16):
        raise ValueError("the mailbox sentinel is one word whose halves agree")
    out = torch.empty(
        (rows, blocks * block_width), dtype=mailbox.dtype, device=mailbox.device
    )
    if rows == 0:
        return out
    use_pdl = enable_pdl and current_platform().is_hopper_plus
    launch = {"launch_pdl": True} if use_pdl else {}
    _gather_mailbox_blocks_kernel[(rows, blocks)](
        mailbox,
        out,
        # The kernel compares int16 halves and stores int32 words: signed images.
        sentinel_word=sentinel - (1 << 32) if sentinel >= 1 << 31 else sentinel,
        sentinel_half=(sentinel & 0xFFFF) - (1 << 16 if sentinel & 0x8000 else 0),
        BLOCKS=blocks,
        BLOCK_WIDTH=block_width,
        BLOCK_STRIDE=mailbox.stride(0),
        ENABLE_PDL=use_pdl,
        num_warps=4,
        **launch,
    )
    return out


@triton.jit(do_not_specialize=["cols", "stride_world", "stride_row", "stride_out"])
def _rank_ordered_fold_kernel(
    parts_ptr,
    out_ptr,
    cols,
    stride_world,
    stride_row,
    stride_out,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < cols
    source = parts_ptr + row * stride_row + col
    acc = tl.load(source, mask=mask).to(tl.float32)
    for rank in tl.static_range(1, WORLD):
        acc = acc + tl.load(source + rank * stride_world, mask=mask).to(tl.float32)
    # A -0.0 sum leaves as +0.0, as the lamport all-reduce kernels send it.
    acc = acc + 0.0
    tl.store(out_ptr + row * stride_out + col, acc.to(out_ptr.dtype.element_ty), mask)


def rank_ordered_fold(parts: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Fold ``[world, rows, cols]`` partials left to right in fp32 into ``out``.

    Every element starts from rank 0 and adds ranks 1..world-1 in order, with
    one final rounding to ``out``'s dtype, so its value depends only on the
    rank axis. A zero sum is stored as +0.0. ``parts`` may be any strided
    view whose last axis is contiguous, such as a last-dim all-gather viewed
    as ``[rows, world, cols]`` and transposed.

    Args:
        parts: ``[world, rows, cols]`` partials.
        out: ``[rows, cols]`` destination with a contiguous last axis.

    Returns:
        ``out``.
    """
    world, rows, cols = parts.shape
    if parts.stride(-1) != 1 or out.stride(-1) != 1 or out.shape != (rows, cols):
        raise ValueError("rank_ordered_fold needs [world, rows, cols] partials")
    if rows and cols:
        block = 1024
        _rank_ordered_fold_kernel[(rows, triton.cdiv(cols, block))](
            parts,
            out,
            cols,
            parts.stride(0),
            parts.stride(1),
            out.stride(0),
            WORLD=world,
            BLOCK=block,
            num_warps=4,
        )
    return out
