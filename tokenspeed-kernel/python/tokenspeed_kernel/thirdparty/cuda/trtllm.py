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

"""Communication fusion kernels (AOT-compiled).
Drop-in replacement for `flashinfer.comm` used by TokenSpeed.
Loads the pre-compiled trtllm_comm.so via tvm_ffi instead of JIT.
Usage:
    import tokenspeed_kernel.comm as comm
    # Then use comm.trtllm_allreduce_fusion(...), comm.AllReduceFusionPattern, etc.
"""

import functools
import logging
import os
from ctypes import c_void_p, cast
from typing import List, Optional, Tuple, Union

import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cuda._prebuilt import load_prebuilt_library
from tokenspeed_kernel.thirdparty.cuda.cuda_ipc import (
    create_shared_buffer,
    cudart,
    free_shared_buffer,
)
from torch.distributed import ProcessGroup

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _round_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


BarrierFlagCount = 256
MAX_COMM_SIZE = 2147483647 & ~((1 << 21) - 1)  # MAX_INT32 rounded down to 2MB


# ---------------------------------------------------------------------------
# AOT module loader (replaces JIT gen_trtllm_comm_module().build_and_load())
# ---------------------------------------------------------------------------


@functools.cache
def _load_trtllm_comm_module():
    return load_prebuilt_library("trtllm_comm")


@functools.cache
def _load_trtllm_mhc_module():
    return load_prebuilt_library("trtllm_mhc")


# ---------------------------------------------------------------------------
# Pattern enums (pure Python, identical to flashinfer)
# ---------------------------------------------------------------------------


class AllReduceStrategyType:
    NCCL = 0
    MIN_LATENCY = 1
    UB = 2
    AUTO = 3
    ONESHOT = 4
    TWOSHOT = 5
    LOWPRECISION = 6


class AllReduceStrategyConfig:
    USE_MEMCPY = 1 << 0
    PUSH_MODE = 1 << 1


class AllReduceFusionOp:
    NONE = 0
    RESIDUAL_RMS_NORM = 1
    LAST_PROCESS_FOR_UB = 2
    RESIDUAL_RMS_PREPOST_NORM = 3
    RESIDUAL_RMS_NORM_QUANT_FP8 = 4
    RESIDUAL_RMS_NORM_QUANT_NVFP4 = 5
    RESIDUAL_RMS_NORM_OUT_QUANT_FP8 = 6
    RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4 = 7
    MOE_ALLREDUCE_RESIDUAL_RMS_NORM = 8
    MOE_FINALIZE_ALLREDUCE_RESIDUAL_RMS_NORM = 9


class AllReduceFusionPattern:
    kAllReduce = 0
    kARResidualRMSNorm = 1
    kARResidualRMSNormFP8Quant = 2
    kARResidualRMSNormFP4Quant = 3
    kARResidualRMSNormOutFP8Quant = 4
    kARResidualRMSNormOutFP4Quant = 5
    kARResidualRMSNormFP8BlockWiseQuant = 6
    kARResidualRMSNormPartialOutFP8BlockWiseQuant = 7
    kARResidualRMSNormPartialOut = 8
    kARResidualAttnResCombine = 9
    kAllReduceLatentNorm = 10
    # The pre/post ("sandwich") norm boundary: MNNVL only, BF16, launched by
    # trtllm_mnnvl_sandwich_norm_allreduce (its own binding); the generic
    # trtllm_allreduce_fusion dispatchers refuse it.
    kARSandwichResidualRMSNorm = 11
    # The same boundary with its norm output also (or only) written as
    # per-token FP8 E4M3 codes and FP32 scales; launched by
    # trtllm_mnnvl_sandwich_norm_allreduce with token_fp8_out.
    kARSandwichResidualRMSNormTokenFP8 = 12


class AllGatherFusionPattern:
    kAllGather = 0
    kAllGatherfusedRMS = 1
    kAllGatherfusedRMSFP8BlockWiseQuant = 2


class ReduceScatterFusionPattern:
    kReduceScatter = 0
    kRSResidualRMSNorm = 1
    kRSResidualRMSNormFP8Quant = 2
    kRSResidualRMSNormFP4Quant = 3
    kRSResidualRMSNormOutFP8Quant = 4
    kRSResidualRMSNormOutFP4Quant = 5
    kRSResidualRMSNormFP8BlockWiseQuant = 6
    kRSAddResidualRMSNormFP8BlockWiseQuant = 7
    kRSAddResidualRMSNorm = 8


class QuantizationSFLayout:
    SWIZZLED_128x4 = 0
    SWIZZLED_8x4 = 1
    LINEAR = 2


# ---------------------------------------------------------------------------
# Lamport initialization
# ---------------------------------------------------------------------------


def trtllm_lamport_initialize(buffer_ptr: int, size: int, dtype: torch.dtype) -> None:
    _load_trtllm_comm_module().trtllm_lamport_initialize(buffer_ptr, size, dtype)


def trtllm_lamport_initialize_all(
    buffer_0_ptr: int,
    buffer_1_ptr: int,
    buffer_2_ptr: int,
    size: int,
    dtype: torch.dtype,
) -> None:
    _load_trtllm_comm_module().trtllm_lamport_initialize_all(
        buffer_0_ptr, buffer_1_ptr, buffer_2_ptr, size, dtype
    )


# ---------------------------------------------------------------------------
# IPC workspace helpers (shared pattern for allreduce/allgather/reducescatter)
# ---------------------------------------------------------------------------


def _create_ipc_workspace(
    tp_rank: int,
    tp_size: int,
    buffer_size: int,
    flag_size: int,
    lamport_comm_size: int,
    use_fp32_lamport: bool,
    group: Optional[ProcessGroup],
) -> Tuple[List[List[int]], torch.Tensor]:
    """Common IPC workspace creation logic."""
    if lamport_comm_size > MAX_COMM_SIZE:
        logging.warning(
            f"lamport_comm_size {lamport_comm_size} > MAX_COMM_SIZE {MAX_COMM_SIZE}, clamping"
        )
        lamport_comm_size = MAX_COMM_SIZE

    lamport_buffer_size = lamport_comm_size * 3

    ipc_handles: List[List[int]] = []
    for size in [buffer_size, flag_size, lamport_buffer_size]:
        aligned_size = _round_up(size, 1 << 21)
        ipc_handles.append(create_shared_buffer(aligned_size, group))

    # Initialize lamport buffer
    aligned_lamport_buffer_size = _round_up(lamport_buffer_size, 1 << 21)
    if use_fp32_lamport:
        trtllm_lamport_initialize(
            ipc_handles[2][tp_rank], aligned_lamport_buffer_size // 4, torch.float32
        )
    else:
        trtllm_lamport_initialize(
            ipc_handles[2][tp_rank], aligned_lamport_buffer_size // 2, torch.float16
        )

    # Build workspace pointer list
    workspace = []
    for ipc_handle in ipc_handles:
        for rank in range(tp_size):
            workspace.append(ipc_handle[rank])

    # Allocate and initialize flags: [0, 0, 0, lamport_comm_size, 0]
    flag_ptr = cudart.cudaMalloc(5 * 4)
    cudart.cudaMemset(flag_ptr, 0, 5 * 4)
    lamport_comm_size_bytes = lamport_comm_size.to_bytes(4, byteorder="little")
    cudart.cudaMemcpy(
        c_void_p(flag_ptr.value + 3 * 4), cast(lamport_comm_size_bytes, c_void_p), 4
    )
    workspace.append(flag_ptr.value)

    workspace_tensor = torch.tensor(
        workspace, dtype=torch.int64, device=torch.device("cuda")
    )

    dist.barrier(group=group)
    return ipc_handles, workspace_tensor


def _destroy_ipc_workspace(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    for ipc_handle in workspace:
        free_shared_buffer(ipc_handle, group)


# ---------------------------------------------------------------------------
# MNNVL-structured one-shot workspace (NVLS multicast + Lamport rotation)
# ---------------------------------------------------------------------------

# Match flashinfer's one-shot traffic threshold. Traffic includes the payload
# sent by every rank, so the token boundary varies with hidden width, dtype,
# and TP size.
_ONESHOT_BYTES_OVERRIDE = os.environ.get("TOKENSPEED_MNNVL_ONESHOT_BYTES")
MNNVL_ONESHOT_BYTES = (
    int(_ONESHOT_BYTES_OVERRIDE) if _ONESHOT_BYTES_OVERRIDE is not None else 1024**2
)


def _mnnvl_oneshot_token_cap(
    hidden_dim: int,
    elem_size: int,
    world_size: int,
    threshold_bytes: int = MNNVL_ONESHOT_BYTES,
) -> int:
    """Maximum token count admitted by the aggregate-traffic rule."""
    return threshold_bytes // (hidden_dim * world_size * elem_size)


def _mnnvl_should_use_oneshot(
    token_num: int,
    hidden_dim: int,
    elem_size: int,
    world_size: int,
    threshold_bytes: int = MNNVL_ONESHOT_BYTES,
) -> bool:
    """Select one-shot when aggregate one-shot traffic is within its limit."""
    return token_num <= _mnnvl_oneshot_token_cap(
        hidden_dim, elem_size, world_size, threshold_bytes
    )


# Two-shot serves calls through 2048 tokens; mirrors kMnnvlTwoShotMaxToken in the
# kernel header. Workspace slot layout: [A: token][rank][hidden] + [B: token][hidden].
MNNVL_TWOSHOT_MAX_TOKEN = 2048

# Single-node calls this large stay on IPC only when its one-shot serves them; mnnvl beats its two-shot.
MNNVL_PREFER_IPC_BYTES = int(
    os.environ.get("TOKENSPEED_MNNVL_PREFER_IPC_BYTES", 12 * 1024 * 1024)
)

# Per-rank bytes where lamport stops beating multimem (4 GB300s: 0.45x at 4 KB, 0.97x at 768 KB).
MNNVL_ALLGATHER_MAX_BYTES = 768 * 1024

_MNNVL_SUPPORTED_PATTERNS = frozenset(
    {
        AllReduceFusionPattern.kAllReduce,
        AllReduceFusionPattern.kARResidualRMSNorm,
        AllReduceFusionPattern.kARResidualAttnResCombine,
        # kAllReduceLatentNorm: the mnnvl kernel handles it, but the wide
        # [latent|hidden] lane makes it a hair slower than IPC lamport on a
        # single node (8.60us vs 6.64 on 8x B300), so _ar_fusion_workspace
        # prefers IPC for it when an IPC workspace exists. Cross-node there is
        # no IPC and the alternative is NCCL, which mnnvl beats ~3.3x --
        # excluding it there crashed K3's latent-MoE tail with no fallback.
        AllReduceFusionPattern.kAllReduceLatentNorm,
        # Served by trtllm_mnnvl_sandwich_norm_allreduce, not by the generic
        # mnnvl dispatcher; listed so the workspace check admits its shapes.
        AllReduceFusionPattern.kARSandwichResidualRMSNorm,
    }
)

# 16 covers 4-node TP16 (Kimi-K3); the NVLink domain spans the rack, so the
# limit was template instantiation, not fabric reach.
_MNNVL_SUPPORTED_WORLD_SIZES = (2, 4, 8, 16)


def _mnnvl_grid_config_ok(hidden_dim: int, elem_size: int) -> bool:
    """Mirror of mnnvl_oneshot_grid_config's feasibility check (exact,
    warp-aligned partition of the hidden dim across one cluster)."""
    vec = 16 // elem_size
    if hidden_dim % vec != 0:
        return False
    threads = hidden_dim // vec
    cluster = 1
    while threads // cluster > 1024:
        cluster *= 2
    return cluster <= 8 and threads % cluster == 0 and (threads // cluster) % 32 == 0


class MnnvlAllReduceFusionWorkspace:
    """Symmetric-memory workspace for the MNNVL-structured one-shot AR.

    Layout: one symm_mem allocation = 3 lamport buffers of
    ``buffer_size_bytes`` each, pre-filled with the fp32 -0.0 sentinel, plus a
    9-word uint32 ``buffer_flags`` rotation-state array (see the protocol notes
    in trtllm_mnnvl_allreduce_fusion.cuh). Passing an instance of this class as
    ``workspace_ptrs`` to :func:`trtllm_allreduce_fusion` routes the call onto
    the mnnvl kernel; a plain int64 tensor keeps the IPC lamport path.
    """

    backend = "mnnvl"

    def __init__(
        self,
        tp_rank: int,
        tp_size: int,
        max_token_num: int,
        hidden_dim: int,
        buffer_size_bytes: int,
        multicast_ptr: int,
        peer_ptrs: torch.Tensor,
        local_ptr: int,
        buffer_flags: torch.Tensor,
        oneshot_token_cap: int,
        refs: tuple,
    ):
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.max_token_num = max_token_num
        self.hidden_dim = hidden_dim
        self.buffer_size_bytes = buffer_size_bytes
        self.multicast_ptr = multicast_ptr
        self.peer_ptrs = peer_ptrs
        self.local_ptr = local_ptr
        self.buffer_flags = buffer_flags
        # Frozen when the allocation is built: dispatch must never re-read an
        # environment override that could select a layout this buffer cannot hold.
        self.oneshot_token_cap = oneshot_token_cap
        self._refs = refs  # keep the symm_mem tensor + handle alive

    def resolve_use_oneshot(
        self, token_num: int, requested: Optional[bool], hidden_dim: int
    ) -> bool:
        """Resolve dispatch against the one-shot lane this workspace owns.

        Arming is grow-only, so the stored cap is the traffic rule at the widest
        width any caller on this group reserved, not at the width in hand: scale
        it, bounded by the rows the buffer was armed for. Scaling rather than
        recomputing keeps dispatch off the environment override. ``hidden_dim``
        is required because every resolution is authoritative -- the last one to
        run decides -- so a caller that omitted it would quietly restore the
        armed-width answer.
        """
        if requested is False:
            return False
        cap = self.oneshot_token_cap * self.hidden_dim // hidden_dim
        return token_num <= min(cap, self.max_token_num)

    def supports_routed_mhc(self, rows: int, world_size: int) -> bool:
        """Check the dedicated BF16 one-shot layout for the six-route mHC kernel."""
        if (
            world_size != self.tp_size
            or world_size not in _MNNVL_SUPPORTED_WORLD_SIZES
            or not 0 < rows <= min(self.max_token_num, 128)
        ):
            return False
        # Fusing finalization beats a separate two-shot through the full
        # 128-row scale tile on TP2/4. Respect explicit traffic limits and
        # keep the ordinary crossover on larger groups.
        if world_size > 4 or _ONESHOT_BYTES_OVERRIDE is not None:
            if not self.resolve_use_oneshot(rows, None, 5120):
                return False
        # The generic supports() may size a two-shot instead. This launch
        # always writes one vector per rank and row into a single buffer.
        return rows * world_size * 5120 * 2 <= self.buffer_size_bytes

    def supports(
        self,
        token_num: int,
        hidden_dim: int,
        dtype: torch.dtype,
        world_size: int,
        pattern_code: int,
        use_oneshot: Optional[bool] = None,
        residual_reduce_scattered: bool = False,
    ) -> bool:
        """Whether this call shape can run on the mnnvl kernel.

        Args:
            token_num: number of tokens in this call.
            hidden_dim: hidden (lane) width of this call.
            dtype: payload dtype (fp16/bf16 only).
            world_size: TP world size of this call.
            pattern_code: AllReduceFusionPattern value.
            use_oneshot: strategy the device launcher will execute.
            residual_reduce_scattered: RS-residual mode (unsupported).

        Returns:
            True when the mnnvl path can serve the call; callers must fall
            back to the IPC lamport workspace otherwise.
        """
        if residual_reduce_scattered:
            return False
        # Both strategies are served through MNNVL_TWOSHOT_MAX_TOKEN when the
        # workspace was sized for the requested shape.
        if world_size != self.tp_size or world_size not in _MNNVL_SUPPORTED_WORLD_SIZES:
            return False
        if dtype not in (torch.bfloat16, torch.float16):
            return False
        if pattern_code not in _MNNVL_SUPPORTED_PATTERNS:
            return False
        # token_num <= 0 would reach cudaLaunchKernelEx with gridDim.x = 0:
        # the launch fails with a STICKY invalid-argument error that poisons
        # the CUDA context, unlike every other rejected shape which raises a
        # recoverable RuntimeError before any launch.
        if token_num <= 0 or token_num > MNNVL_TWOSHOT_MAX_TOKEN:
            return False
        use_oneshot = self.resolve_use_oneshot(token_num, use_oneshot, hidden_dim)
        # Validate the layout selected by the real device parameter. Resolution
        # above downgrades an unsafe forced one-shot request to the always-sized
        # two-shot layout.
        if not use_oneshot:
            stage_tokens = -(-token_num // world_size) * world_size
            lane_tokens = 2 * stage_tokens
        else:
            lane_tokens = token_num * world_size
        payload = lane_tokens * hidden_dim * dtype.itemsize
        if payload > self.buffer_size_bytes:
            return False
        return _mnnvl_grid_config_ok(hidden_dim, dtype.itemsize)


def trtllm_create_mnnvl_workspace_for_all_reduce_fusion(
    tp_rank: int,
    tp_size: int,
    max_token_num: int,
    hidden_dim: int,
    group: Optional[ProcessGroup] = None,
    dtype_elem_size: int = 2,
) -> MnnvlAllReduceFusionWorkspace:
    """Create the symmetric-memory workspace for the mnnvl one-shot AR.

    Collective: every rank of ``group`` must call this in lockstep (symm_mem
    rendezvous). Raises when NVLS multicast is unavailable; callers should
    probe capabilities first (see ops/communication/trtllm.py).

    Args:
        tp_rank: this rank within the group.
        tp_size: group world size (2, 4, 8 or 16).
        max_token_num: maximum tokens per call; clamped to
            ``MNNVL_TWOSHOT_MAX_TOKEN``.
        hidden_dim: maximum hidden (lane) width the workspace must hold.
        group: the process group to rendezvous over.
        dtype_elem_size: payload element size in bytes (2 for bf16/fp16).

    Returns:
        MnnvlAllReduceFusionWorkspace bound to this group.
    """
    import torch.distributed._symmetric_memory as symm_mem

    if tp_size not in _MNNVL_SUPPORTED_WORLD_SIZES:
        raise RuntimeError(f"mnnvl workspace: unsupported tp_size {tp_size}")

    device = torch.device("cuda", torch.cuda.current_device())
    ws_max_token = min(max_token_num, MNNVL_TWOSHOT_MAX_TOKEN)
    oneshot_threshold_bytes = MNNVL_ONESHOT_BYTES
    oneshot_token_cap = _mnnvl_oneshot_token_cap(
        hidden_dim, dtype_elem_size, tp_size, oneshot_threshold_bytes
    )
    # ONE buffer serves BOTH kernels, so it must fit whichever layout is larger:
    #   two-shot: 2 stages of ceil(T/tp)*tp vectors (SCATTER is shard-local);
    #   one-shot: T*tp vectors, but only through its creation-time traffic cap.
    # Routed mHC can reuse spare two-shot capacity for its one-shot exchange.
    # It checks the actual buffer size and never grows this allocation.
    stage_tokens = -(-ws_max_token // tp_size) * tp_size
    lane_tokens = max(
        2 * stage_tokens,
        min(ws_max_token, oneshot_token_cap) * tp_size,
    )
    bytes_per_buffer = _round_up(lane_tokens * hidden_dim * dtype_elem_size, 32)
    total_bytes = 3 * bytes_per_buffer

    buf = symm_mem.empty(total_bytes // 4, dtype=torch.float32, device=device)
    handle = symm_mem.rendezvous(buf, group)
    multicast_ptr = handle.multicast_ptr
    if multicast_ptr is None or multicast_ptr == 0:
        raise RuntimeError("mnnvl workspace: NVLS multicast mapping unavailable")

    # The allocation may be larger than requested; partition the actual size
    # and initialize the WHOLE local allocation (not just the requested
    # prefix) with the fp32 -0.0 Lamport sentinel.
    # Round to 32, not 16: the kernel's two-stage layout puts stage 1 at
    # bytes_per_buffer // 2, and that base must stay 16-byte aligned for the
    # 128-bit lamport accesses. 16-aligned bpb only guarantees 8-aligned bpb/2.
    buffer_size_bytes = handle.buffer_size // 3 // 32 * 32
    if buffer_size_bytes < bytes_per_buffer:
        raise RuntimeError("mnnvl workspace: symmetric allocation too small")
    handle.get_buffer(tp_rank, (handle.buffer_size // 4,), torch.float32).fill_(-0.0)

    # Rotation state, same layout as flashinfer's buffer_flags:
    # [cur idx, dirty idx, bytes per buffer, dirty stages, bytes_to_clear[4],
    #  arrival counter]
    buffer_flags = torch.tensor(
        [0, 2, buffer_size_bytes, 0, 0, 0, 0, 0, 0],
        dtype=torch.uint32,
        device=device,
    )
    local_ptr = int(handle.buffer_ptrs[tp_rank])
    # Two-shot phase A scatters each rank's shard to its OWNER only, so the
    # kernel needs every peer's unicast base, not just the local one and the
    # multicast VA. Broadcasting there (as one-shot does) would make two-shot
    # move MORE bytes than one-shot, defeating its purpose.
    peer_ptrs = torch.tensor(
        [int(pt) for pt in handle.buffer_ptrs], dtype=torch.int64, device=device
    )

    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier(group=group)

    return MnnvlAllReduceFusionWorkspace(
        tp_rank=tp_rank,
        tp_size=tp_size,
        max_token_num=ws_max_token,
        hidden_dim=hidden_dim,
        buffer_size_bytes=buffer_size_bytes,
        multicast_ptr=int(multicast_ptr),
        peer_ptrs=peer_ptrs,
        local_ptr=local_ptr,
        buffer_flags=buffer_flags,
        oneshot_token_cap=oneshot_token_cap,
        refs=(buf, handle),
    )


def mnnvl_allgather_serves(
    allgather_in: torch.Tensor, workspace: MnnvlAllReduceFusionWorkspace
) -> bool:
    """Whether ``trtllm_mnnvl_allgather`` gathers ``[T, W]`` rows of this shape on ``workspace``.

    Args:
        allgather_in: ``[T, W]`` rows of this rank.
        workspace: The group's workspace.

    Returns:
        True for 16-bit rows whose shape the one-shot exchange serves.
    """
    if allgather_in.dim() != 2:
        return False
    token_num, width = allgather_in.shape
    # Refuse only on what every rank shares: a rank-local refusal strands its peers.
    return (
        allgather_in.dtype.itemsize == 2
        and 0 < token_num
        and 0 < width <= 4096
        and width % 128 == 0
        and token_num * width * 2 <= MNNVL_ALLGATHER_MAX_BYTES
        # Each 16-bit value travels as a 32-bit word.
        and token_num * workspace.tp_size * width * 4 <= workspace.buffer_size_bytes
    )


def trtllm_mnnvl_allgather(
    allgather_in: torch.Tensor,
    workspace: MnnvlAllReduceFusionWorkspace,
    launch_with_pdl: bool,
) -> Optional[torch.Tensor]:
    """One-shot all-gather on the all-reduce workspace, bit for bit.

    Args:
        allgather_in: ``[T, W]`` 16-bit rows of this rank.
        workspace: The group's workspace.
        launch_with_pdl: Launch with programmatic dependent launch.

    Returns:
        ``[T, world * W]`` with rank ``r``'s rows in columns ``r * W``, or None
        when the workspace does not serve the rows.
    """
    token_num, width = allgather_in.shape
    if not mnnvl_allgather_serves(allgather_in, workspace):
        return None
    if allgather_in.stride() != (width, 1) or allgather_in.data_ptr() % 16:
        allgather_in = allgather_in.clone(memory_format=torch.contiguous_format)
    out = allgather_in.new_empty((token_num, workspace.tp_size * width))
    _load_trtllm_comm_module().trtllm_mnnvl_allgather(
        allgather_in,
        out,
        workspace.tp_size,
        workspace.tp_rank,
        workspace.multicast_ptr,
        workspace.local_ptr,
        workspace.buffer_flags,
        launch_with_pdl,
    )
    return out


def trtllm_mnnvl_sandwich_norm_allreduce(
    workspace: MnnvlAllReduceFusionWorkspace,
    allreduce_in: torch.Tensor,
    residual_in: torch.Tensor,
    post_norm_gamma: torch.Tensor,
    rms_gamma: torch.Tensor,
    norm_out: Optional[torch.Tensor],
    residual_out: torch.Tensor,
    *,
    world_rank: int,
    use_oneshot: bool,
    rms_eps: float,
    x_scale: float,
    residual_scale: float,
    trigger_completion_at_end: bool = True,
    launch_with_pdl: Optional[bool] = None,
    token_fp8_out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> None:
    """Launch the pre/post norm boundary (kARSandwichResidualRMSNorm) on ``workspace``.

    The MNNVL one-shot or two-shot all-reduce of ``allreduce_in`` with the
    epilogue of trtllm_mnnvl_sandwich_norm.cuh: ``a = RMSNorm(sum;
    post_norm_gamma)``, ``residual_out = RN(RN(x_scale * a) +
    RN(residual_scale * residual_in))``, ``norm_out = RMSNorm(residual_out;
    rms_gamma)``, both norms with ``rms_eps``. All tensors are contiguous
    BF16; ``use_oneshot`` is the strategy ``workspace.resolve_use_oneshot``
    gave for this call.

    ``token_fp8_out=(codes, scales)`` (kARSandwichResidualRMSNormTokenFP8)
    also writes ``norm_out`` quantized per token, as
    ``ops/quantization/triton.py``'s ``fp8_quantize_per_token`` quantizes the
    BF16 ``norm_out``: contiguous FP8 E4M3 ``[T, H]`` codes and FP32 ``[T]``
    (or ``[T, 1]``) scales. ``norm_out`` may then be None: only the codes and
    scales are written. Without ``token_fp8_out`` the launch is the BF16
    pattern's and ``norm_out`` is required.

    Raises:
        RuntimeError: the workspace does not serve this shape and strategy.
    """
    token_num, hidden_dim = allreduce_in.shape
    world_size = workspace.tp_size
    if not workspace.supports(
        token_num,
        hidden_dim,
        allreduce_in.dtype,
        world_size,
        AllReduceFusionPattern.kARSandwichResidualRMSNorm,
        use_oneshot=use_oneshot,
    ):
        raise RuntimeError(
            "mnnvl workspace does not serve this sandwich norm call "
            f"(token_num={token_num}, hidden_dim={hidden_dim}, "
            f"dtype={allreduce_in.dtype}, use_oneshot={use_oneshot})"
        )
    launch_with_pdl = pdl_enabled() if launch_with_pdl is None else launch_with_pdl
    if token_fp8_out is not None:
        codes, scales = token_fp8_out
        _load_trtllm_comm_module().trtllm_mnnvl_sandwich_norm_allreduce_token_fp8(
            allreduce_in,
            residual_in,
            post_norm_gamma,
            rms_gamma,
            norm_out,
            residual_out,
            codes,
            scales,
            world_size,
            world_rank,
            token_num,
            hidden_dim,
            workspace.multicast_ptr,
            workspace.local_ptr,
            workspace.peer_ptrs,
            workspace.buffer_flags,
            launch_with_pdl,
            use_oneshot,
            trigger_completion_at_end,
            float(rms_eps),
            float(x_scale),
            float(residual_scale),
        )
        return
    if norm_out is None:
        raise ValueError("norm_out is required without token_fp8_out")
    _load_trtllm_comm_module().trtllm_mnnvl_sandwich_norm_allreduce(
        allreduce_in,
        residual_in,
        post_norm_gamma,
        rms_gamma,
        norm_out,
        residual_out,
        world_size,
        world_rank,
        token_num,
        hidden_dim,
        workspace.multicast_ptr,
        workspace.local_ptr,
        workspace.peer_ptrs,
        workspace.buffer_flags,
        launch_with_pdl,
        use_oneshot,
        trigger_completion_at_end,
        float(rms_eps),
        float(x_scale),
        float(residual_scale),
    )


# ---------------------------------------------------------------------------
# AllReduce fusion
# ---------------------------------------------------------------------------

# One-shot payload ceiling in MiB per world size, for the IPC lamport path.
# 16 extrapolates the 4->8 halving (64 -> 42 -> ~21): without an entry
# `.get(world, 0)` returns 0, which silently forced every TP16 call onto the
# two-shot path regardless of size.
_ar_oneshot_heuristics: dict = {2: 512, 4: 64, 8: 42, 16: 21}


def _ar_should_use_oneshot(
    token_num: int, hidden_dim: int, dtype: torch.dtype, world_size: int
) -> bool:
    comm_size_mb = (
        token_num * hidden_dim * 2 * world_size * dtype.itemsize / 1024 / 1024
    )
    return comm_size_mb <= _ar_oneshot_heuristics.get(world_size, 0)


def trtllm_create_ipc_workspace_for_all_reduce_fusion(
    tp_rank: int,
    tp_size: int,
    max_token_num: int,
    hidden_dim,
    use_fp32_lamport: bool = False,
    group: Optional[ProcessGroup] = None,
    create_metadata: bool = False,
) -> Union[
    Tuple[List[List[int]], torch.Tensor],
    Tuple[List[List[int]], torch.Tensor, dict],
]:
    elem_size = 4 if use_fp32_lamport else 2
    buffer_size = tp_size * max_token_num * hidden_dim * elem_size
    flag_size = tp_size * BarrierFlagCount * 4
    lamport_comm_size = tp_size * max_token_num * hidden_dim * elem_size

    ipc_handles, workspace_tensor = _create_ipc_workspace(
        tp_rank,
        tp_size,
        buffer_size,
        flag_size,
        lamport_comm_size,
        use_fp32_lamport,
        group,
    )

    if create_metadata:
        metadata = {
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "max_token_num": max_token_num,
            "hidden_dim": hidden_dim,
            "use_fp32_lamport": use_fp32_lamport,
            "buffer_size": buffer_size,
            "flag_size": flag_size,
            "lamport_comm_size": min(lamport_comm_size, MAX_COMM_SIZE),
        }
        return ipc_handles, workspace_tensor, metadata
    return ipc_handles, workspace_tensor


def trtllm_destroy_ipc_workspace_for_all_reduce_fusion(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    _destroy_ipc_workspace(workspace, group)


def trtllm_allreduce_fusion(
    allreduce_in: torch.Tensor,
    world_size: int,
    world_rank: int,
    token_num: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    trigger_completion_at_end: bool,
    fp32_acc: bool,
    pattern_code: int,
    launch_with_pdl: Optional[bool] = None,
    use_oneshot: Optional[bool] = None,
    allreduce_out: Optional[torch.Tensor] = None,
    residual_in: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
    norm_out: Optional[torch.Tensor] = None,
    partial_norm_out: Optional[torch.Tensor] = None,
    quant_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
    rms_gamma: Optional[torch.Tensor] = None,
    rms_eps: Optional[float] = None,
    scale_factor: Optional[Union[torch.Tensor, float]] = None,
    layout_code: Optional[int] = None,
    metadata: Optional[dict] = None,
    residual_reduce_scattered: bool = False,
    max_sm_to_use: Optional[int] = None,
    attnres_m: Optional[torch.Tensor] = None,
    attnres_s: Optional[torch.Tensor] = None,
    attnres_acc: Optional[torch.Tensor] = None,
    attnres_res_w: Optional[torch.Tensor] = None,
    attnres_out_norm_w: Optional[torch.Tensor] = None,
    latent_width: Optional[int] = None,
) -> None:
    launch_with_pdl = pdl_enabled() if launch_with_pdl is None else launch_with_pdl
    if use_oneshot is None:
        if isinstance(workspace_ptrs, MnnvlAllReduceFusionWorkspace):
            use_oneshot = workspace_ptrs.resolve_use_oneshot(
                token_num, None, hidden_dim
            )
        else:
            use_oneshot = _ar_should_use_oneshot(
                token_num, hidden_dim, allreduce_in.dtype, world_size
            )

    if isinstance(workspace_ptrs, MnnvlAllReduceFusionWorkspace):
        use_oneshot = workspace_ptrs.resolve_use_oneshot(
            token_num, use_oneshot, hidden_dim
        )
        # MNNVL-structured one-shot path: single NVLS multicast payload store,
        # local-buffer Lamport polling, same FusedOp epilogues.
        # RuntimeError, not assert: callers such as PrefillGraph catch
        # RuntimeError to degrade to eager prefill, while an AssertionError
        # escapes and kills every scheduler at startup. An assert would also
        # vanish under `python -O`, letting an unsupported call reach the
        # kernel.
        if not workspace_ptrs.supports(
            token_num,
            hidden_dim,
            allreduce_in.dtype,
            world_size,
            pattern_code,
            use_oneshot=use_oneshot,
            residual_reduce_scattered=residual_reduce_scattered,
        ):
            raise RuntimeError(
                "mnnvl workspace does not support this call "
                f"(token_num={token_num}, hidden_dim={hidden_dim}, "
                f"dtype={allreduce_in.dtype}, pattern={pattern_code}, "
                f"use_oneshot={use_oneshot})"
            )
        _load_trtllm_comm_module().trtllm_mnnvl_allreduce_fusion(
            allreduce_in,
            world_size,
            world_rank,
            token_num,
            hidden_dim,
            workspace_ptrs.multicast_ptr,
            workspace_ptrs.local_ptr,
            workspace_ptrs.peer_ptrs,
            workspace_ptrs.buffer_flags,
            launch_with_pdl,
            use_oneshot,
            trigger_completion_at_end,
            fp32_acc,
            pattern_code,
            allreduce_out,
            residual_in,
            residual_out,
            norm_out,
            rms_gamma,
            rms_eps,
            attnres_m,
            attnres_s,
            attnres_acc,
            attnres_res_w,
            attnres_out_norm_w,
            latent_width,
        )
        return

    if not use_oneshot:
        assert not residual_reduce_scattered, "Currently not supported!"
        assert token_num > world_size, "sequence length should be larger than tp_size"

    required_lamport_comm_size = (
        token_num * hidden_dim * 2 * world_size
        if allreduce_in.dtype != torch.float32
        else token_num * hidden_dim * 4 * world_size
    )
    if required_lamport_comm_size > MAX_COMM_SIZE and use_oneshot:
        logging.warning(
            f"required_lamport_comm_size {required_lamport_comm_size} > MAX_COMM_SIZE. Falling back to twoshot."
        )
        use_oneshot = False

    if scale_factor is not None:
        if isinstance(scale_factor, torch.Tensor):
            scale_factor = scale_factor.to(torch.float32)
        else:
            scale_factor = torch.tensor(
                [scale_factor], dtype=torch.float32, device=allreduce_in.device
            )

    _load_trtllm_comm_module().trtllm_allreduce_fusion(
        allreduce_in,
        world_size,
        world_rank,
        token_num,
        hidden_dim,
        workspace_ptrs,
        launch_with_pdl,
        use_oneshot,
        trigger_completion_at_end,
        fp32_acc,
        residual_reduce_scattered,
        pattern_code,
        allreduce_out,
        residual_in,
        residual_out,
        norm_out,
        partial_norm_out,
        quant_out,
        scale_out,
        rms_gamma,
        rms_eps,
        scale_factor,
        layout_code,
        max_sm_to_use,
        attnres_m,
        attnres_s,
        attnres_acc,
        attnres_res_w,
        attnres_out_norm_w,
        latent_width,
    )


# ---------------------------------------------------------------------------
# AllGather fusion
# ---------------------------------------------------------------------------

_ag_oneshot_heuristics: dict = {2: 256, 4: 128, 8: 64, 16: 32}


def _ag_should_use_oneshot(
    token_num: int, hidden_dim: int, dtype: torch.dtype, world_size: int
) -> bool:
    comm_size_mb = (
        token_num * hidden_dim * 2 * world_size * dtype.itemsize / 1024 / 1024
    )
    return comm_size_mb <= _ag_oneshot_heuristics.get(world_size, 0)


def trtllm_create_ipc_workspace_for_allgather_fusion(
    tp_rank: int,
    tp_size: int,
    max_token_num: int,
    hidden_dim,
    use_fp32_lamport: bool = False,
    group: Optional[ProcessGroup] = None,
    create_metadata: bool = False,
) -> Union[
    Tuple[List[List[int]], torch.Tensor],
    Tuple[List[List[int]], torch.Tensor, dict],
]:
    # AllGather: buffer_size is NOT multiplied by tp_size
    buffer_size = max_token_num * hidden_dim * 2
    flag_size = tp_size * BarrierFlagCount * 4
    lamport_comm_size = (
        max_token_num * hidden_dim * 2
        if not use_fp32_lamport
        else max_token_num * hidden_dim * 4
    )

    ipc_handles, workspace_tensor = _create_ipc_workspace(
        tp_rank,
        tp_size,
        buffer_size,
        flag_size,
        lamport_comm_size,
        use_fp32_lamport,
        group,
    )

    if create_metadata:
        metadata = {
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "max_token_num": max_token_num,
            "hidden_dim": hidden_dim,
            "use_fp32_lamport": use_fp32_lamport,
            "buffer_size": buffer_size,
            "flag_size": flag_size,
            "lamport_comm_size": min(lamport_comm_size, MAX_COMM_SIZE),
        }
        return ipc_handles, workspace_tensor, metadata
    return ipc_handles, workspace_tensor


def trtllm_destroy_ipc_workspace_for_allgather_fusion(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    _destroy_ipc_workspace(workspace, group)


def trtllm_allgather_fusion(
    allgather_in: torch.Tensor,
    world_size: int,
    world_rank: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    trigger_completion_at_end: bool,
    num_token_current_rank: int,
    allgather_out: torch.Tensor,
    num_token_all_group: int,
    launch_with_pdl: Optional[bool] = None,
    pattern_code: int = AllGatherFusionPattern.kAllGather,
    use_oneshot: Optional[bool] = None,
    fp32_acc: bool = False,
    x_norm_out: Optional[torch.Tensor] = None,
    y_norm_out: Optional[torch.Tensor] = None,
    quant_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
    x_rms_gamma: Optional[torch.Tensor] = None,
    y_rms_gamma: Optional[torch.Tensor] = None,
    x_rms_eps: Optional[float] = 1e-6,
    y_rms_eps: Optional[float] = 1e-6,
    q_lora_rank: int = 0,
    kv_lora_rank: int = 0,
    qk_rope_head_dim: int = 0,
) -> None:
    launch_with_pdl = pdl_enabled() if launch_with_pdl is None else launch_with_pdl
    assert (
        q_lora_rank % 128 == 0
    ), f"q_lora_rank ({q_lora_rank}) must be divisible by block_size (128)"
    assert hidden_dim <= 2112, f"hidden_dim ({hidden_dim}) must be <= 2112"
    total_rank = q_lora_rank + kv_lora_rank + qk_rope_head_dim
    assert total_rank == hidden_dim, (
        f"q_lora_rank + kv_lora_rank + qk_rope_head_dim must equal hidden_dim, "
        f"got {total_rank} != {hidden_dim}"
    )

    if use_oneshot is None:
        use_oneshot = _ag_should_use_oneshot(
            num_token_all_group, hidden_dim, allgather_in.dtype, world_size
        )

    required_lamport_comm_size = (
        num_token_all_group * hidden_dim * 2
        if allgather_in.dtype != torch.float32
        else num_token_all_group * hidden_dim * 4
    )
    if required_lamport_comm_size > MAX_COMM_SIZE and use_oneshot:
        logging.warning(
            f"required_lamport_comm_size {required_lamport_comm_size} > MAX_COMM_SIZE. Falling back."
        )
        use_oneshot = False

    _load_trtllm_comm_module().trtllm_allgather_fusion(
        allgather_in,
        world_size,
        world_rank,
        hidden_dim,
        workspace_ptrs,
        launch_with_pdl,
        use_oneshot,
        trigger_completion_at_end,
        fp32_acc,
        pattern_code,
        num_token_current_rank,
        num_token_all_group,
        allgather_out,
        x_norm_out,
        y_norm_out,
        quant_out,
        scale_out,
        x_rms_gamma,
        y_rms_gamma,
        x_rms_eps,
        y_rms_eps,
        q_lora_rank,
        kv_lora_rank,
        qk_rope_head_dim,
    )


# ---------------------------------------------------------------------------
# ReduceScatter fusion
# ---------------------------------------------------------------------------

_rs_oneshot_heuristics: dict = {2: 256, 4: 128, 8: 64, 16: 32}


def _rs_should_use_oneshot(
    token_num: int, hidden_dim: int, dtype: torch.dtype, world_size: int
) -> bool:
    comm_size_mb = (
        token_num * hidden_dim * 2 * world_size * dtype.itemsize / 1024 / 1024
    )
    return comm_size_mb <= _rs_oneshot_heuristics.get(world_size, 0)


def trtllm_create_ipc_workspace_for_reduce_scatter_fusion(
    tp_rank: int,
    tp_size: int,
    max_token_num: int,
    hidden_dim,
    use_fp32_lamport: bool = False,
    group: Optional[ProcessGroup] = None,
    create_metadata: bool = False,
) -> Union[
    Tuple[List[List[int]], torch.Tensor],
    Tuple[List[List[int]], torch.Tensor, dict],
]:
    buffer_size = tp_size * max_token_num * hidden_dim * 2
    flag_size = tp_size * BarrierFlagCount * 4
    lamport_comm_size = (
        tp_size * max_token_num * hidden_dim * 2
        if not use_fp32_lamport
        else tp_size * max_token_num * hidden_dim * 4
    )

    ipc_handles, workspace_tensor = _create_ipc_workspace(
        tp_rank,
        tp_size,
        buffer_size,
        flag_size,
        lamport_comm_size,
        use_fp32_lamport,
        group,
    )

    if create_metadata:
        metadata = {
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "max_token_num": max_token_num,
            "hidden_dim": hidden_dim,
            "use_fp32_lamport": use_fp32_lamport,
            "buffer_size": buffer_size,
            "flag_size": flag_size,
            "lamport_comm_size": min(lamport_comm_size, MAX_COMM_SIZE),
        }
        return ipc_handles, workspace_tensor, metadata
    return ipc_handles, workspace_tensor


def trtllm_destroy_ipc_workspace_for_reduce_scatter_fusion(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    _destroy_ipc_workspace(workspace, group)


def trtllm_reducescatter_fusion(
    reducescatter_in: torch.Tensor,
    world_size: int,
    world_rank: int,
    token_num: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    trigger_completion_at_end: bool,
    fp32_acc: bool,
    num_token_current_rank: int,
    pattern_code: int,
    launch_with_pdl: Optional[bool] = None,
    use_oneshot: Optional[bool] = None,
    reducescatter_out: Optional[torch.Tensor] = None,
    add_in: Optional[torch.Tensor] = None,
    residual_in: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
    norm_out: Optional[torch.Tensor] = None,
    quant_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
    rms_gamma: Optional[torch.Tensor] = None,
    rms_eps: Optional[float] = None,
    scale_factor: Optional[Union[torch.Tensor, float]] = None,
    layout_code: Optional[int] = None,
    metadata: Optional[dict] = None,
) -> None:
    launch_with_pdl = pdl_enabled() if launch_with_pdl is None else launch_with_pdl
    if use_oneshot is None:
        use_oneshot = _rs_should_use_oneshot(
            token_num, hidden_dim, reducescatter_in.dtype, world_size
        )

    if not use_oneshot:
        assert token_num > world_size, "sequence length should be larger than tp_size"

    if pattern_code == ReduceScatterFusionPattern.kRSResidualRMSNormFP8BlockWiseQuant:
        assert use_oneshot, "FP8 blockwise quant requires oneshot!"

    required_lamport_comm_size = (
        token_num * hidden_dim * 2 * world_size
        if reducescatter_in.dtype != torch.float32
        else token_num * hidden_dim * 4 * world_size
    )
    if required_lamport_comm_size > MAX_COMM_SIZE and use_oneshot:
        logging.warning(
            f"required_lamport_comm_size {required_lamport_comm_size} > MAX_COMM_SIZE. Falling back."
        )
        use_oneshot = False

    if scale_factor is not None:
        if isinstance(scale_factor, torch.Tensor):
            scale_factor = scale_factor.to(torch.float32)
        else:
            scale_factor = torch.tensor(
                [scale_factor], dtype=torch.float32, device=reducescatter_in.device
            )

    _load_trtllm_comm_module().trtllm_reducescatter_fusion(
        reducescatter_in,
        world_size,
        world_rank,
        token_num,
        hidden_dim,
        workspace_ptrs,
        launch_with_pdl,
        use_oneshot,
        trigger_completion_at_end,
        fp32_acc,
        pattern_code,
        num_token_current_rank,
        reducescatter_out,
        add_in,
        residual_in,
        residual_out,
        norm_out,
        quant_out,
        scale_out,
        rms_gamma,
        rms_eps,
        scale_factor,
        layout_code,
    )
