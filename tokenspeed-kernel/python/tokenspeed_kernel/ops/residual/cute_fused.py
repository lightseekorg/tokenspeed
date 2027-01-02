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

"""Register the fused Blackwell gated-residual mix kernel."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from functools import cache

import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import resolve_kernel_override
from tokenspeed_kernel.signature import format_signatures

try:
    from cuda.bindings import driver as cuda_driver
    from cuda.bindings.driver import CUstream
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.runtime import from_dlpack
    from cutlass.utils.hardware_info import HardwareInfo
    from tokenspeed_kernel.thirdparty.cute_dsl.hc_fused import FusedGatedResidualKernel

    _AVAILABLE = True
except (ImportError, NotImplementedError):
    _AVAILABLE = False

_CACHE_LOCK = threading.Lock()
_WORKSPACES = {}
_WORKSPACE_LOCK = threading.Lock()
_WORKSPACE_REGION: Callable[[], AbstractContextManager[object]] = nullcontext
_PROBE_SPLIT_K = 16
_MAX_AUTO_TOKENS = 256
# (maximum automatic rows, minimum rows for one-round or streaming tiles).
# At H2048, the generic N16 tile wins through 96 rows.
_SM107_HC_ROW_LIMITS = {(4, 2560, 320): (448, 65), (4, 2048, 256): (576, 97)}
_MAX_REGISTERED_ROWS = max(limit for limit, _ in _SM107_HC_ROW_LIMITS.values())
_MAX_OVERRIDE_TOKENS = 1024
_MAX_LAYOUT_BYTES = (1 << 31) - 1
_PLANS = {}
_CAPACITIES = {}
_WARMED = set()
_RESIDENT_CTA_BUDGET = 96
_MAX_AUTO_MMA_STEPS = 640
_EVICT_UP_WEIGHTS_FIRST = True
_EVICT_DOWN_WEIGHTS_FIRST = True
_UP_L2_PREFETCH_K = 256
_USE_UP_TANH = True
_USE_UP_TOKEN_TAIL = True
_USE_NATIVE64_DOWN_X_RETENTION = True


def _up_l2_prefetch_k(split_k: int, reuse_down_storage: bool) -> int:
    # Other tactics lack the DownDone-to-publication overlap used by this hint.
    return _UP_L2_PREFETCH_K if split_k == 1 and reuse_down_storage else 0


def supports_fused_hc_shape(hc_count: int, hidden_size: int, lowrank: int) -> bool:
    """Whether the model dimensions fit the fused layouts and offset range.

    Args:
        hc_count: Number of residual branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix projection.

    Returns:
        Whether the dimensions satisfy the packed Down layout, Up row alignment,
        and signed 32-bit byte extents of the BF16/FP16 layouts.
    """
    # Down uses K64 slabs and the Up weights need 16-byte row alignment.
    # Bound the largest layout so the epilogues can keep row offsets in i32.
    return (
        hc_count > 1
        and hidden_size > 0
        and hidden_size % 64 == 0
        and lowrank > 0
        and lowrank % 8 == 0
        and 2 * hc_count * hidden_size * max(_MAX_OVERRIDE_TOKENS, lowrank + hc_count)
        <= _MAX_LAYOUT_BYTES
    )


@cache
def _resident_clusters(index: int, stream: int) -> int:
    # CuTe queries cuOccupancyMaxActiveClusters with the device's maximum
    # shared-memory allocation. The stream also identifies a green context.
    with torch.cuda.device(index):
        return HardwareInfo(index).get_max_active_clusters(
            _PROBE_SPLIT_K, CUstream(stream)
        )


def supports_fused_hc(device: torch.device) -> bool:
    """Whether six 16-CTA clusters fit the current device and stream context.

    The occupancy result is cached permanently by device and stream. Concurrent
    occupancy changes are not re-evaluated; if they invalidate this assumption,
    the cooperative launch fails rather than hanging.
    """
    if not _AVAILABLE or not current_platform().is_blackwell:
        return False
    props = torch.cuda.get_device_properties(device)
    if (
        props.multi_processor_count < 96
        or props.shared_memory_per_block_optin < 227 * 1024
    ):
        return False
    index = torch.cuda.current_device() if device.index is None else device.index
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    return _resident_clusters(index, stream) >= 6


def set_gated_residual_workspace_region(
    region: Callable[[], AbstractContextManager[object]],
) -> None:
    """Allocate later persistent fused mix workspaces inside ``region()``.

    The workspaces are process-wide and keep their contents across calls, so a
    runtime that releases memory passes a scope that preserves their storage.
    A process has one such region: the runtime registers it once, before kernel
    warmup, and a later call replaces it for workspaces allocated afterwards.

    Args:
        region: Factory of the allocation scope entered around each new
            workspace, including layouts first reached after warmup. CUDA
            graph capture never allocates one.
    """
    global _WORKSPACE_REGION
    _WORKSPACE_REGION = region


def _workspace_for_plan(
    device: torch.device,
    projection_rows: int,
    partial_stride: int,
    workers: int,
    clusters: int,
    grid_clusters: int,
    slot_rows: int,
    lowrank: int,
    reduction_groups: int,
    split_k: int,
    projection_tiles: int,
):
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    # The runtime orders model launches on one execution lane. Persistent HC
    # state is therefore owned by its layout, not by the CUDA stream handle.
    key = (
        index,
        projection_rows,
        partial_stride,
        workers,
        clusters,
        grid_clusters,
        slot_rows,
        lowrank,
        reduction_groups,
        split_k,
        projection_tiles,
    )
    workspace = _WORKSPACES.get(key)
    if workspace is None:
        with _WORKSPACE_LOCK:
            workspace = _WORKSPACES.get(key)
            if workspace is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "fused CuTe HC workspace is not initialized for CUDA graph "
                        "capture; warm up this workspace layout before capture"
                    )
                # Persistent scratch can be reused by calls made outside the
                # inference-mode context that first warmed this layout.
                workspace_rows = workers * slot_rows
                if workspace_rows * lowrank * 2 > _MAX_LAYOUT_BYTES or (
                    reduction_groups > 1
                    and workspace_rows * partial_stride * reduction_groups * 4
                    > _MAX_LAYOUT_BYTES
                ):
                    raise ValueError("fused CuTe HC workspace exceeds 32-bit offsets")
                with torch.inference_mode(False), _WORKSPACE_REGION():
                    workspace = _workspace_tensors(
                        device,
                        partial_stride,
                        workers,
                        clusters,
                        grid_clusters,
                        slot_rows,
                        lowrank,
                        reduction_groups,
                    )
                _WORKSPACES[key] = workspace
    return workspace


def _workspace_tensors(
    device: torch.device,
    partial_stride: int,
    workers: int,
    clusters: int,
    grid_clusters: int,
    slot_rows: int,
    lowrank: int,
    reduction_groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate one layout's activation storage, partials and epochs."""
    # Ordered BF16/FP16 calls reuse opaque 16-bit storage through
    # an invocation-typed view. Reducers overwrite every consumed
    # post-SiLU activation.
    activation_storage = torch.empty(
        (workers * slot_rows, lowrank), device=device, dtype=torch.int16
    )
    partials = (
        torch.empty(
            (workers * slot_rows, partial_stride * reduction_groups),
            device=device,
            dtype=torch.float32,
        )
        if reduction_groups > 1
        else activation_storage
    )
    epochs = torch.zeros(
        2 * workers * grid_clusters
        + workers * (clusters // reduction_groups) * int(reduction_groups > 1),
        device=device,
        dtype=torch.int64,
    )
    return activation_storage, partials, epochs


def _checked(result):
    if result[0] != cuda_driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA occupancy query failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def _capacity(compiled, kernel, device: torch.device, stream: CUstream):
    """Query cluster capacity for the compiled function's exact launch storage."""
    compiled.to(device.index)
    libraries = compiled.jit_module.cuda_library
    if len(libraries) != 1:
        raise RuntimeError("Expected one CuTe HC device library")
    library = cuda_driver.CUlibrary(int(libraries[0]))
    kernel_count = _checked(cuda_driver.cuLibraryGetKernelCount(library))
    if kernel_count != 1:
        raise RuntimeError("Expected one CuTe HC kernel in the device library")
    handles = _checked(cuda_driver.cuLibraryEnumerateKernels(kernel_count, library))
    function = _checked(cuda_driver.cuKernelGetFunction(handles[0]))
    smem_limit = _checked(
        cuda_driver.cuFuncGetAttribute(
            cuda_driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            function,
        )
    )
    config = cuda_driver.CUlaunchConfig()
    config.blockDimX, config.blockDimY, config.blockDimZ = kernel.threads, 1, 1
    config.gridDimX = kernel.physical_clusters
    config.gridDimY = kernel.split_k
    config.gridDimZ = kernel.workers
    if kernel.cta_shared_bytes > smem_limit:
        raise ValueError("HC shared storage exceeds the compiled opt-in limit")
    config.sharedMemBytes = kernel.cta_shared_bytes
    config.hStream = stream
    attribute = cuda_driver.CUlaunchAttribute()
    attribute.id = cuda_driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    attribute.value.clusterDim.x = 1
    attribute.value.clusterDim.y = kernel.split_k
    attribute.value.clusterDim.z = 1
    config.attrs, config.numAttrs = [attribute], 1
    return _checked(cuda_driver.cuOccupancyMaxActiveClusters(function, config))


_HC_S4_N16 = (4, 64, 16, 1, 1, 5, 32)
_HC_S8_N32 = (8, 64, 32, 1, 1, 5, 32)
# (first row, last row, generic tactic, tiles once S8 needs two rounds or None)
_SM107_HC_ROW_TILES = (
    (65, 96, _HC_S4_N16, None),
    (97, 192, (4, 64, 32, 1, 1, 5, 32), None),
    (193, None, (4, 128, 32, 1, 1, 4, 32), (4, 64, 64, 5)),
)
# (split_k, M_proj, B_mma, stages) of the one-round SM107 tiles.
_SM107_HC_ONE_ROUND_TILES = (8, 64, 64, 5)
# Streaming (split_k, M_proj, B_mma, max Down stages); 16 groups imply S1 and M64.
_SM107_HC_STREAM_TILES = (1, 64, 64, 5)
_SM107_HC_STREAM_GROUPS = 16
# Fewest B_mma token tiles at which streaming measured faster than split-K.
_SM107_HC_STREAM_MIN_TILES = 2


def _one_round_rows(
    projection_rows: int,
    split_k: int,
    m: int,
    n: int,
    reduction_groups: int,
    pipelines_per_cta: int,
) -> int:
    """Rows that one resident round of a plan covers on this stream.

    Each n-row token tile takes a split_k-CTA cluster per M tile of the
    projection rows and per reduction group; ``pipelines_per_cta`` groups
    share a CTA.
    """
    index = torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(index).cuda_stream)
    clusters = (projection_rows + m - 1) // m * reduction_groups // pipelines_per_cta
    return n * (_cluster_capacity_hint(index, stream, split_k) // clusters)


def _streaming_tiles(
    rows: int, hc_count: int, hidden_size: int, lowrank: int, projection_rows: int
) -> tuple[int, int, int, int] | None:
    """Select an SM107 streaming tile that fits in one resident round."""
    split_k, m, n, stages = _SM107_HC_STREAM_TILES
    tiles = (rows + n - 1) // n
    if tiles < _SM107_HC_STREAM_MIN_TILES:
        return None

    groups = _SM107_HC_STREAM_GROUPS
    pipes, _, _ = _local_pipeline_parameters(n, hc_count, hidden_size, lowrank, groups)
    if rows <= _one_round_rows(projection_rows, split_k, m, n, groups, pipes):
        return _SM107_HC_STREAM_TILES

    # With injection, N96 beat split-K at 288 and 320 rows with four
    # resident workers. Require one round for the entire tuned range.
    tuned_max_rows = 320
    if (
        (hc_count, hidden_size, lowrank) == (4, 2560, 320)
        and projection_rows == lowrank + hc_count
        and 257 <= rows <= tuned_max_rows
    ):
        n = 96
        pipes, _, _ = _local_pipeline_parameters(
            n, hc_count, hidden_size, lowrank, groups
        )
        resident_rows = _one_round_rows(projection_rows, split_k, m, n, groups, pipes)
        if resident_rows >= tuned_max_rows:
            return split_k, m, n, stages
    return None


def _tactic(rows: int, projection_rows: int):
    # S, M_proj, B_mma, L_proj, L_batch, stages, F_mma. The single
    # parameterized kernel also supports S=1 and cluster-local projection loops.
    if rows <= 16:
        return 16, 64, 8 if rows <= 8 else 16, 1, 1, 5, 32
    if rows <= 32:
        return _HC_S8_N32
    if rows <= 96:
        return _HC_S4_N16
    if rows <= 192:
        return 4, 64, 32, 1, 1, 5, 32
    return 4, 128, 32, 1, 1, 4, 32


def _epilogue_threads(token_tile: int, down_token_parts: int) -> int:
    return (
        min(512, 128 * (token_tile // down_token_parts // 8))
        if token_tile >= 32
        else 128
    )


def _reduction_groups(hc_count: int, hidden_size: int, lowrank: int) -> int:
    return 16 if lowrank > 6 * 64 and hc_count * hidden_size >= 4 * lowrank else 1


@cache
def _cluster_capacity_hint(index: int, stream: int, split_k: int) -> int:
    with torch.cuda.device(index):
        return HardwareInfo(index).get_max_active_clusters(split_k, CUstream(stream))


def _evict_down_weights_first_tactic(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    token_tile: int,
    split_k: int,
    projection_tile: int,
    pipelines_per_cta: int,
    reduction_groups: int,
    workers: int,
    rounds: int,
    projection_tiles: int,
    batch_tiles: int,
    token_tile_batches: int,
    up_clusters: int,
) -> bool:
    if not _EVICT_DOWN_WEIGHTS_FIRST:
        return False
    if not (
        hc_count == 4
        and hidden_size == 8192
        and lowrank == 1024
        and split_k == 1
        and reduction_groups == 16
        and workers
        == rounds
        == projection_tiles
        == batch_tiles
        == token_tile_batches
        == 1
        and up_clusters == 0
    ):
        return False
    # Cold measurements support these finite buckets; other native plans retain
    # their existing policy, including the configured rows96 warm case.
    return (
        pipelines_per_cta == 2
        and projection_tile == 64
        and token_tile in (8, 16, 24, 32, 128)
    )


def _up_sigmoid_mode_tactic(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    token_tile: int,
    split_k: int,
    projection_tile: int,
    pipelines_per_cta: int,
    reduction_groups: int,
    workers: int,
    rounds: int,
    projection_tiles: int,
    batch_tiles: int,
    token_tile_batches: int,
    up_clusters: int,
    full_tiles: bool,
) -> str:
    if (
        _USE_UP_TANH
        and hc_count == 4
        and hidden_size == 8192
        and lowrank == 1024
        and split_k == 1
        and reduction_groups == 16
        and (
            (
                token_tile in (64, 192)
                and projection_tile == 64
                and pipelines_per_cta == 2
            )
            or (token_tile == 96 and projection_tile == 128 and pipelines_per_cta == 1)
        )
        and workers
        == rounds
        == projection_tiles
        == batch_tiles
        == token_tile_batches
        == 1
        and up_clusters == 0
        and full_tiles
    ):
        return "tanh"
    return "exp_rcp"


def _up_token_tail_overlap_tactic(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    token_tile: int,
    split_k: int,
    projection_tile: int,
    pipelines_per_cta: int,
    reduction_groups: int,
    workers: int,
    rounds: int,
    projection_tiles: int,
    batch_tiles: int,
    token_tile_batches: int,
    up_clusters: int,
    full_tiles: bool,
) -> bool:
    return (
        _USE_UP_TOKEN_TAIL
        and hc_count == 4
        and hidden_size == 8192
        and lowrank == 1024
        and token_tile == 256
        and split_k == 1
        and reduction_groups == 16
        and projection_tile == 128
        and pipelines_per_cta == 1
        and workers
        == rounds
        == projection_tiles
        == batch_tiles
        == token_tile_batches
        == 1
        and up_clusters == 0
        and full_tiles
    )


def _legacy_up_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int, split_k: int
) -> bool:
    # K64 covers rank 320 without padding. Keep its weights cached across
    # token workers while reusing Down's operand arena.
    return (
        (hc_count, hidden_size, lowrank) == (4, 2560, 320)
        and token_tile == 16
        and split_k == 4
    )


def _evict_up_weights_first_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int, split_k: int
) -> bool:
    return _EVICT_UP_WEIGHTS_FIRST and not _legacy_up_tactic(
        hc_count, hidden_size, lowrank, token_tile, split_k
    )


def _up_k_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int, split_k: int
) -> int:
    # Ranks up to 64 fit in one packed TMA slab and use a K64 tile.
    if lowrank <= 64 or _legacy_up_tactic(
        hc_count, hidden_size, lowrank, token_tile, split_k
    ):
        return 64
    if (
        hc_count == 4
        and hidden_size == 8192
        and lowrank == 1024
        and token_tile in (8, 16, 64)
    ):
        return 64
    return 64 if token_tile > 64 else 128


def _down_x_cache_mode_tactic(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    token_tile: int,
    split_k: int,
    workers: int,
    rounds: int,
    projection_tiles: int,
    batch_tiles: int,
    token_tile_batches: int,
    up_clusters: int,
    full_tiles: bool,
) -> str:
    if hc_count == 4 and hidden_size == 8192 and lowrank == 1024:
        if token_tile in (96, 128, 192, 256):
            return "evict_last"
        # A large generic batch can also use N64, with several workers.
        if (
            _USE_NATIVE64_DOWN_X_RETENTION
            and token_tile == 64
            and full_tiles
            and split_k == 1
            and workers
            == rounds
            == projection_tiles
            == batch_tiles
            == token_tile_batches
            == 1
            and up_clusters == 0
        ):
            return "evict_last"
    return "native"


def _up_output_parts_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int
) -> int:
    return 1


def _up_stage_counts_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int
) -> tuple[int, int] | None:
    if hc_count == 4 and hidden_size == 8192 and lowrank == 1024 and token_tile == 192:
        return (3, 2)
    return None


def _down_k_order_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int, split_k: int
) -> str:
    if _legacy_up_tactic(hc_count, hidden_size, lowrank, token_tile, split_k):
        return "paired"
    if hc_count == 4 and hidden_size == 8192 and lowrank == 1024:
        if token_tile in (96, 128, 192):
            return "paired"
        if token_tile == 256:
            return "contiguous"
    return "interleaved"


def _rotate_up_k_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int
) -> bool:
    return (
        hc_count == 4
        and hidden_size == 8192
        and lowrank == 1024
        and token_tile in (8, 16, 24, 32, 64, 96, 128)
    )


def _token_major_up_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int
) -> bool:
    return (
        hc_count == 4
        and hidden_size == 8192
        and lowrank == 1024
        and token_tile in (96, 128, 256)
    )


def _up_token_parts_tactic(
    hc_count: int, hidden_size: int, lowrank: int, token_tile: int
) -> int:
    return (
        2
        if hc_count == 4
        and hidden_size == 8192
        and lowrank == 1024
        and token_tile == 256
        else 1
    )


@cache
def _local_pipeline_parameters(
    token_tile: int,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    reduction_groups: int,
) -> tuple[int, int, int]:
    """Choose shared and TMEM capacity for finite native tile buckets."""
    if (
        token_tile in (96, 256)
        and hc_count == 4
        and hidden_size == 8192
        and lowrank == 1024
    ):
        return 1, 256, 227 * 1024
    if token_tile == 8 and hc_count == 4 and hidden_size == 8192 and lowrank == 1024:
        return 2, 128, 111 * 1024
    branch_tile = min(4, hc_count & -hc_count)
    if token_tile >= 16 and reduction_groups > 1 and branch_tile == hc_count:
        return 2, 128, 111 * 1024
    return 1, 256, 227 * 1024


@cache
def _activation_tactic(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    tactic: tuple[int, int, int, int, int, int, int],
    tile_batches: int,
    reduction_groups: int,
) -> tuple[int, int, int, int, int, int, int, bool, bool]:
    """Choose fixed operand lifetimes within the native tactic's shared budget."""
    split_k, m, n, lp, lb, stages, f = tactic
    pipes, up_columns, shared_budget = _local_pipeline_parameters(
        n, hc_count, hidden_size, lowrank, reduction_groups
    )
    reuse = (
        n > 16
        or reduction_groups > 1
        or _legacy_up_tactic(hc_count, hidden_size, lowrank, n, split_k)
    )
    if not _AVAILABLE:
        return (*tactic, False, reuse)

    def geometry(down_stages, pin, reuse_storage):
        return FusedGatedResidualKernel(
            hc_count=hc_count,
            hidden_size=hidden_size,
            lowrank=lowrank,
            up_k=_up_k_tactic(hc_count, hidden_size, lowrank, n, split_k),
            down_x_cache_mode=_down_x_cache_mode_tactic(
                hc_count,
                hidden_size,
                lowrank,
                n,
                split_k,
                1,
                1,
                lp,
                lb,
                tile_batches,
                0,
                False,
            ),
            down_k_order=_down_k_order_tactic(
                hc_count, hidden_size, lowrank, n, split_k
            ),
            projection_tile=m,
            token_tile=n,
            token_major_up=_token_major_up_tactic(hc_count, hidden_size, lowrank, n),
            up_output_parts=_up_output_parts_tactic(hc_count, hidden_size, lowrank, n),
            up_token_parts=_up_token_parts_tactic(hc_count, hidden_size, lowrank, n),
            up_stage_counts=_up_stage_counts_tactic(hc_count, hidden_size, lowrank, n),
            rotate_up_k=_rotate_up_k_tactic(hc_count, hidden_size, lowrank, n),
            epilogue_threads=min(_epilogue_threads(n, 1), 256 if pipes > 1 else 512),
            down_token_parts=1,
            projection_rows=projection_rows,
            partial_stride=((projection_rows + 31) // 32) * 32,
            split_k=split_k,
            reduction_groups=reduction_groups,
            projection_tiles=lp,
            batch_tiles=lb,
            token_tile_batches=tile_batches,
            workers=1,
            up_clusters=0,
            stages=down_stages,
            pin_up_activation=pin,
            reuse_down_storage=reuse_storage,
            final_tile=f,
            rounds=1,
            use_pdl=False,
            scale=1.0,
            weights_independent=True,
            evict_up_weights_first=_evict_up_weights_first_tactic(
                hc_count, hidden_size, lowrank, n, split_k
            ),
            evict_down_weights_first=_evict_down_weights_first_tactic(
                hc_count,
                hidden_size,
                lowrank,
                n,
                split_k,
                m,
                pipes,
                reduction_groups,
                1,
                1,
                lp,
                lb,
                tile_batches,
                0,
            ),
            single_tile=False,
            full_tiles=False,
            pipelines_per_cta=pipes,
            up_columns=up_columns,
            pipeline_shared_budget=shared_budget,
            down_pair_reduction="auto",
            down_producer_mode="auto",
            up_activation_ready_mode="auto",
            up_l2_prefetch_k=_up_l2_prefetch_k(split_k, reuse_storage),
            up_sigmoid_mode="exp_rcp",
            up_token_tail_overlap=False,
        )

    # The preferred Down depth must leave room for at least one Up tile.
    # Model geometry can make the initial depth too large, especially when
    # several branch groups require an extra mix buffer.
    for down_stages in range(stages, 0, -1):
        try:
            baseline = geometry(down_stages, False, reuse)
        except ValueError as error:
            if str(error) not in (
                "HC tactic leaves no shared memory for an Up K tile",
                "Actual pipeline layout exceeds its explicit shared budget",
            ):
                raise
            if down_stages == 1:
                raise
            continue
        stages = down_stages
        tactic = (split_k, m, n, lp, lb, stages, f)
        break
    if baseline.up_steps <= 1 or baseline.up_k_tiles <= 1:
        return (*tactic, False, reuse)
    required_weights = (
        min(stages, baseline.up_stages)
        if n <= 16 and reduction_groups > 1
        else baseline.up_stages if n <= 16 else min(2, baseline.up_stages)
    )
    # Streaming ranks benefit from a complete retained activation and a deeper
    # Down pipe. Reuse only after the final Down epilogue acknowledges its arena.
    retained_reuse = reuse or baseline.up_k_tiles > baseline.up_stages
    choices = (stages, max(1, stages - 1)) if n <= 16 else (stages,)
    for down_stages in choices:
        try:
            retained = geometry(down_stages, True, retained_reuse)
        except ValueError as error:
            if str(error) not in (
                "HC tactic leaves no shared memory for an Up K tile",
                "Actual pipeline layout exceeds its explicit shared budget",
            ):
                raise
            continue
        if retained.up_stages >= required_weights:
            return split_k, m, n, lp, lb, down_stages, f, True, retained_reuse
    return (*tactic, False, reuse)


def _model_tactic(
    rows: int, hc_count: int, hidden_size: int, lowrank: int, projection_rows: int
) -> tuple[int, int, int, int, int, int, int, bool, bool, int]:
    """Apply model geometry to the finite native CTA tactics and reduction groups."""
    wide_native = (
        hc_count == 4 and hidden_size == 8192 and lowrank == 1024 and 65 <= rows <= 256
    )
    tactic = _tactic(rows, projection_rows)
    measured_limit, sm107_large_start = _measured_row_limits(
        hc_count, hidden_size, lowrank
    )
    # Only replace the generic tactic of a range, preserving forced tactics.
    if measured_limit is not None and 32 < rows <= 64 and tactic == _HC_S4_N16:
        tactic = _HC_S8_N32
    split_k, m, n, lp, lb, stages, f = tactic
    stream_tiles = None
    if sm107_large_start is not None and 16 < rows <= 64 and tactic == _HC_S8_N32:
        # Both projections fit in the six resident 16-CTA clusters.
        split_k, n = 16, 32 if rows <= 32 else 64
    elif sm107_large_start is not None and rows >= sm107_large_start:
        for first, last, generic, otherwise in _SM107_HC_ROW_TILES:
            if rows < first or (last is not None and rows > last) or tactic != generic:
                continue
            stream_tiles = _streaming_tiles(
                rows, hc_count, hidden_size, lowrank, projection_rows
            )
            one_round = _SM107_HC_ONE_ROUND_TILES
            if stream_tiles is not None:
                # Up waits per activation K tile instead of one global READY.
                split_k, m, n, stages = stream_tiles
            elif rows <= _one_round_rows(projection_rows, *one_round[:3], 1, 1):
                split_k, m, n, stages = one_round
            elif otherwise is not None:
                split_k, m, n, stages = otherwise
            break
    if projection_rows > 6 * m:
        # Four-CTA clusters expose more Up output work at the resident limit.
        # Keep enough independent projection tiles while buffering their K loop.
        split_k, m = 4, 64
        if rows >= 64:
            n, stages = 64, 3
    reduction_groups = (
        4
        if (hc_count, hidden_size, lowrank) == (4, 8192, 1024)
        and rows > 128
        and not wide_native
        else _reduction_groups(hc_count, hidden_size, lowrank)
    )
    if stream_tiles is not None:
        reduction_groups = _SM107_HC_STREAM_GROUPS
    if wide_native:
        n = 96 if rows <= 96 else 128 if rows <= 128 else 192 if rows <= 192 else 256
        stages = 8 if n == 96 else 6 if n == 128 else 4
    if hc_count == 4 and hidden_size == 8192 and lowrank == 1024 and 16 < rows <= 24:
        # A finite 24-token bucket avoids the eight padded rows of N32.
        n = 24
    pipes, _, _ = _local_pipeline_parameters(
        n, hc_count, hidden_size, lowrank, reduction_groups
    )
    if reduction_groups > 1:
        split_k, m = 1, 64 if pipes > 1 else 128
    k_blocks = (hc_count * hidden_size + 127) // 128
    split_k = min(
        split_k, 1 << ((max(1, k_blocks // reduction_groups)).bit_length() - 1)
    )
    stages = min(
        stages,
        (k_blocks + split_k * reduction_groups - 1) // (split_k * reduction_groups),
    )
    cluster_budget = _RESIDENT_CTA_BUDGET // split_k
    if reduction_groups > 1:
        index = torch.cuda.current_device()
        stream = int(torch.cuda.current_stream(index).cuda_stream)
        cluster_budget = (
            _cluster_capacity_hint(index, stream, split_k) * pipes // reduction_groups
        )
    lp = max(lp, (projection_rows + cluster_budget * m - 1) // (cluster_budget * m))
    tactic = _activation_tactic(
        hc_count,
        hidden_size,
        lowrank,
        projection_rows,
        (split_k, m, n, lp, lb, stages, f),
        (
            2
            if (hc_count, hidden_size, lowrank) == (4, 8192, 1024)
            and 96 < rows <= 128
            and n <= 64
            else 1
        ),
        reduction_groups,
    )
    return (
        *_down_tactic(
            hc_count, hidden_size, lowrank, projection_rows, tactic, reduction_groups
        ),
        reduction_groups,
    )


@cache
def _down_tactic(
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    tactic: tuple[int, int, int, int, int, int, int, bool, bool],
    reduction_groups: int,
) -> tuple[int, int, int, int, int, int, int, bool, bool]:
    """Pair a larger Down K tile with stages that fit the existing arena."""
    split_k, m, n, lp, lb, stages, f, pin, reuse = tactic
    pipes, up_columns, shared_budget = _local_pipeline_parameters(
        n, hc_count, hidden_size, lowrank, reduction_groups
    )
    if (
        (hc_count == 4 and hidden_size == 8192 and lowrank == 1024 and n > 64)
        or pipes > 1
        or not _AVAILABLE
        or reduction_groups == 1
        or not reuse
        or hc_count * hidden_size % (split_k * reduction_groups * 256)
    ):
        return tactic
    down_stages = min(stages, 3 if n <= 16 else 2)
    if down_stages == stages:
        return tactic
    # Preserve the parent's activation lifetime and Up stages. A real geometry
    # check accounts for the extra branch-mix storage of other G values.
    probe = FusedGatedResidualKernel(
        hc_count=hc_count,
        hidden_size=hidden_size,
        lowrank=lowrank,
        up_k=_up_k_tactic(hc_count, hidden_size, lowrank, n, split_k),
        down_x_cache_mode=_down_x_cache_mode_tactic(
            hc_count, hidden_size, lowrank, n, split_k, 1, 1, lp, lb, 1, 0, False
        ),
        down_k_order=_down_k_order_tactic(hc_count, hidden_size, lowrank, n, split_k),
        projection_tile=m,
        token_tile=n,
        token_major_up=_token_major_up_tactic(hc_count, hidden_size, lowrank, n),
        up_output_parts=_up_output_parts_tactic(hc_count, hidden_size, lowrank, n),
        up_token_parts=_up_token_parts_tactic(hc_count, hidden_size, lowrank, n),
        up_stage_counts=_up_stage_counts_tactic(hc_count, hidden_size, lowrank, n),
        rotate_up_k=_rotate_up_k_tactic(hc_count, hidden_size, lowrank, n),
        epilogue_threads=min(_epilogue_threads(n, 1), 256 if pipes > 1 else 512),
        down_token_parts=1,
        projection_rows=projection_rows,
        partial_stride=((projection_rows + 31) // 32) * 32,
        split_k=split_k,
        reduction_groups=reduction_groups,
        projection_tiles=lp,
        batch_tiles=lb,
        token_tile_batches=1,
        workers=1,
        up_clusters=0,
        stages=down_stages,
        pin_up_activation=pin,
        reuse_down_storage=reuse,
        final_tile=f,
        rounds=1,
        use_pdl=False,
        scale=1.0,
        weights_independent=True,
        evict_up_weights_first=_evict_up_weights_first_tactic(
            hc_count, hidden_size, lowrank, n, split_k
        ),
        evict_down_weights_first=_evict_down_weights_first_tactic(
            hc_count,
            hidden_size,
            lowrank,
            n,
            split_k,
            m,
            pipes,
            reduction_groups,
            1,
            1,
            lp,
            lb,
            1,
            0,
        ),
        single_tile=False,
        full_tiles=False,
        pipelines_per_cta=pipes,
        up_columns=up_columns,
        pipeline_shared_budget=shared_budget,
        down_pair_reduction="auto",
        down_producer_mode="auto",
        up_activation_ready_mode="auto",
        up_l2_prefetch_k=_up_l2_prefetch_k(split_k, reuse),
        up_sigmoid_mode="exp_rcp",
        up_token_tail_overlap=False,
    )
    if probe.down_k != 256:
        return tactic
    return split_k, m, n, lp, lb, down_stages, f, pin, reuse


def _measured_row_limits(
    hc_count: int, hidden_size: int, lowrank: int
) -> tuple[int | None, int | None]:
    """Return the measured automatic limit and the first large SM107 tile row."""
    dims = (hc_count, hidden_size, lowrank)
    if current_platform().arch_version == ArchVersion(10, 7):
        return _SM107_HC_ROW_LIMITS.get(dims, (None, None))
    if dims == (4, 2560, 320):
        # Earlier Blackwell parts keep S8/N32 and the original automatic limit.
        return _MAX_AUTO_TOKENS, None
    return None, None


def _automatic_token_limit(hc_count: int, hidden_size: int, lowrank: int) -> int:
    limit, _ = _measured_row_limits(hc_count, hidden_size, lowrank)
    return _MAX_AUTO_TOKENS if limit is None else limit


def prefers_fused_hc(
    rows: int,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
) -> bool:
    """Return whether automatic selection supports the fused implementation.

    Use measured row limits where available; otherwise count K16 instructions
    in M64 units against the conservative resident-worker budget.

    Args:
        rows: Number of token rows in this invocation.
        hc_count: Number of residual branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix projection.

    Returns:
        Whether automatic selection supports this row count and geometry.
    """
    if rows < 1 or not supports_fused_hc_shape(hc_count, hidden_size, lowrank):
        return False
    measured_limit, _ = _measured_row_limits(hc_count, hidden_size, lowrank)
    if measured_limit is not None:
        return rows <= measured_limit
    if rows > _MAX_AUTO_TOKENS:
        return False
    projection_rows = lowrank + hc_count
    s, m, n, lp, lb, stages, f, pin, reuse, _ = _model_tactic(
        rows, hc_count, hidden_size, lowrank, projection_rows
    )
    clusters = (projection_rows + m * lp - 1) // (m * lp)
    ctas = clusters * s
    workers = max(1, _RESIDENT_CTA_BUDGET // ctas)
    rounds = (rows + n * lb * workers - 1) // (n * lb * workers)
    branches = min(4, hc_count & -hc_count)
    final = max(f, 64 // branches)
    up_steps = ((hidden_size // final + ctas - 1) // ctas) * (hc_count // branches)
    down_k = (hc_count * hidden_size + s * 128 - 1) // (s * 128)
    down_work = down_k * 8 * lp * (m // 64)
    up_work = up_steps * ((lowrank + 15) // 16) * (branches * final // 64)
    return rounds * lb * (down_work + up_work) <= _MAX_AUTO_MMA_STEPS


def warmup(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    *,
    projection_rows: int,
    projection_scale: float,
    weights_independent: bool,
    override: str | None,
    solution: str | None,
) -> None:
    """Warm eligible fused mix tactics, including tails and scheduling rounds.

    Args:
        normalized: Prototype supplying device, dtype and residual width.
        projection_weight: Loaded down/inject projection weight.
        up_weight: Loaded mix-up projection weight.
        hc_count: Number of residual branches.
        hidden_size: Width of each branch.
        lowrank: Rank of the mix gate bottleneck.
        projection_rows: Logical down/inject rows before storage padding.
        projection_scale: Scale applied to the down/inject projection.
        weights_independent: Whether weights are ready before the PDL wait.
        override: Call-site kernel override. Global overrides follow dispatch
            precedence for eligibility and the row bound.
        solution: Explicit solution choice, preserved during selection.

    Returns:
        None. Eligible plans and workspaces remain cached for serving.
    """
    effective_override = resolve_kernel_override(
        "residual", "hyperconnection_mix", override
    )
    if (
        effective_override not in (None, "cute_fused", "cute_fused_hyperconnection_mix")
        or (effective_override is None and solution not in (None, "cute_fused"))
        or not supports_fused_hc_shape(hc_count, hidden_size, lowrank)
        or not weights_independent
        or not supports_fused_hc(normalized.device)
        or normalized.dtype not in (torch.bfloat16, torch.float16)
    ):
        return
    from tokenspeed_kernel.ops.residual import select_gated_residual_mix_kernel

    max_rows = (
        _automatic_token_limit(hc_count, hidden_size, lowrank)
        if effective_override is None
        else _MAX_OVERRIDE_TOKENS
    )
    key = (
        normalized.device.index,
        normalized.dtype,
        hc_count,
        hidden_size,
        lowrank,
        projection_rows,
        projection_scale,
        weights_independent,
        pdl_enabled(),
        max_rows,
        int(torch.cuda.current_stream(normalized.device).cuda_stream),
    )
    if key in _WARMED:
        return
    token_counts = range(1, max_rows + 1)
    if effective_override is None:
        token_counts = [
            rows
            for rows in token_counts
            if prefers_fused_hc(
                rows,
                hc_count,
                hidden_size,
                lowrank,
            )
        ]
    if not token_counts:
        _WARMED.add(key)
        return
    sample = normalized.new_zeros((token_counts[-1], normalized.shape[1]))
    # Rows select both eligibility and bounded full/tail and scheduling variants.
    for rows in token_counts:
        inputs = sample[:rows]
        selected, _ = select_gated_residual_mix_kernel(
            inputs,
            projection_weight,
            up_weight,
            hc_count,
            hidden_size,
            lowrank,
            weights_independent=weights_independent,
            override=override,
            solution=solution,
        )
        if selected.name != "cute_fused_hyperconnection_mix":
            continue
        selected(
            inputs,
            projection_weight,
            up_weight,
            hc_count,
            hidden_size,
            lowrank,
            projection_rows,
            projection_scale,
            weights_independent,
        )
    _WARMED.add(key)


if _AVAILABLE:

    @register_kernel(
        "residual",
        "hyperconnection_mix",
        name="cute_fused_hyperconnection_mix",
        solution="cute_fused",
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 9),
        ),
        signatures=format_signatures(
            ("normalized", "projection_weight", "up_weight"),
            "dense",
            {torch.bfloat16, torch.float16},
        ),
        traits={
            # Batch size selects a CTA tactic, not a separate implementation.
            # Larger batches use the GEMM/Triton path to avoid fused regressions.
            "num_tokens": frozenset(range(1, _MAX_REGISTERED_ROWS + 1)),
            "fused_shape_supported": frozenset({True}),
            "fused_workload_supported": frozenset({True}),
            "contiguous": frozenset({True}),
            "deterministic": frozenset({False, True}),
            "weights_independent": frozenset({True}),
            "fused_tma_aligned": frozenset({True}),
            "fused_grid_supported": frozenset({True}),
        },
        priority=Priority.SPECIALIZED,
    )
    def cute_fused_hyperconnection_mix(
        normalized: torch.Tensor,
        projection_weight: torch.Tensor,
        up_weight: torch.Tensor,
        hc_count: int,
        hidden_size: int,
        lowrank: int,
        projection_rows: int,
        projection_scale: float,
        weights_independent: bool,
        packed_up_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run down, SiLU, up and gate/output in one tiled CuTe kernel.

        Args follow the public ``gated_residual_mix`` contract. Independent
        weights must already be ready and remain immutable within forward;
        the conservative value also waits for a PDL weight producer. Returns
        the mixed tensor and optional inject logits, owned by this invocation.

        Different row counts and streams share a compiled plan within the same
        CTA tactic, resident-worker count and scheduling-round bucket, with
        separate full/tail tile variants. The input layout supplies rows at
        launch; grid sizing and tail masks remain dynamic. Cooperative
        workspaces reserve the tactic's resident worker capacity, with a fixed
        READY/CONSUMED split across row changes. Calls which share a workspace
        must be ordered on the model execution lane. Warm each tactic/round
        bucket and each capture stream's occupancy result before graph capture;
        capture may then use a previously unseen row count in that bucket. Plan
        and occupancy caches live for the process lifetime; diagnostic callers
        must not scan unbounded scale or stream variants.
        """
        rows = int(normalized.shape[0])
        # Native MMA tiles already cover the projection tail. TMA should see
        # only logical rows instead of fetching model-loading padding.
        projection_weight = projection_weight[:projection_rows]
        tensors = (normalized, projection_weight, up_weight)
        if (
            not supports_fused_hc(normalized.device)
            or not supports_fused_hc_shape(hc_count, hidden_size, lowrank)
            or not 1 <= rows <= _MAX_OVERRIDE_TOKENS
            or normalized.dtype not in (torch.bfloat16, torch.float16)
            or any(not t.is_contiguous() or t.data_ptr() % 16 for t in tensors)
        ):
            raise ValueError(
                "fused CuTe HC requires six resident Blackwell clusters and 16-byte-aligned "
                "contiguous BF16/FP16 tensors, H divisible by 64 and R by 8, "
                f"32-bit layout byte extents, and at most {_MAX_OVERRIDE_TOKENS} rows"
            )
        with torch.cuda.device(normalized.device):
            out = torch.empty(
                (rows, hidden_size), dtype=normalized.dtype, device=normalized.device
            )
            inject = (
                torch.empty(
                    (rows, hc_count), dtype=normalized.dtype, device=normalized.device
                )
                if projection_rows != lowrank
                else None
            )
            stream_id = int(torch.cuda.current_stream(normalized.device).cuda_stream)
            stream = CUstream(stream_id)
            enable_pdl = pdl_enabled()
            tactic = _model_tactic(
                rows, hc_count, hidden_size, lowrank, projection_rows
            )
            split_k, m, n, lp, lb, stages, f, pin, reuse, reduction_groups = tactic
            pipes, up_columns, shared_budget = _local_pipeline_parameters(
                n, hc_count, hidden_size, lowrank, reduction_groups
            )
            single_tile = rows <= n and lb == 1 and pipes == 1
            full_tiles = rows % n == 0
            token_tile_batches = (
                2
                if (hc_count, hidden_size, lowrank) == (4, 8192, 1024)
                and 96 < rows <= 128
                and n <= 64
                else 1
            )
            # A stream changes available occupancy (for example in a green
            # context), but it does not change generated code. The final plan
            # key adds the worker count derived from that occupancy below.
            static_key = (
                normalized.device.index,
                normalized.dtype,
                hc_count,
                hidden_size,
                lowrank,
                tactic,
                token_tile_batches,
                single_tile,
                full_tiles,
                projection_rows,
                ((projection_rows + 31) // 32) * 32,
                enable_pdl,
                projection_scale,
                weights_independent,
                _evict_up_weights_first_tactic(
                    hc_count, hidden_size, lowrank, n, split_k
                ),
                _USE_UP_TANH,
                _USE_UP_TOKEN_TAIL,
                # The final plan key also includes actual worker count.
                _EVICT_DOWN_WEIGHTS_FIRST,
                min(_epilogue_threads(n, 1), 256 if pipes > 1 else 512),
                pipes,
                up_columns,
                shared_budget,
                _up_k_tactic(hc_count, hidden_size, lowrank, n, split_k),
                _token_major_up_tactic(hc_count, hidden_size, lowrank, n),
                _up_output_parts_tactic(hc_count, hidden_size, lowrank, n),
                _up_token_parts_tactic(hc_count, hidden_size, lowrank, n),
                _up_stage_counts_tactic(hc_count, hidden_size, lowrank, n),
                _rotate_up_k_tactic(hc_count, hidden_size, lowrank, n),
                _down_k_order_tactic(hc_count, hidden_size, lowrank, n, split_k),
                _USE_NATIVE64_DOWN_X_RETENTION,
            )

            def operands_for(
                kernel: FusedGatedResidualKernel, launch: bool
            ) -> tuple[object, ...]:
                workers = (
                    (rows + n * lb - 1) // (n * lb)
                    if kernel.clusters == 1
                    else kernel.workers
                )
                layout = (
                    kernel.partial_stride,
                    workers,
                    kernel.clusters,
                    kernel.grid_clusters,
                    kernel.slot_rows,
                    lowrank,
                    kernel.reduction_groups,
                )
                # Compiles see a transient layout; only launches keep a workspace.
                activation_storage, partials, epochs = (
                    _workspace_for_plan(
                        normalized.device,
                        projection_rows,
                        *layout,
                        kernel.split_k,
                        kernel.projection_tiles,
                    )
                    if launch
                    else _workspace_tensors(normalized.device, *layout)
                )
                values = (
                    normalized.unsqueeze(-1),
                    projection_weight.unsqueeze(-1),
                    up_weight.unsqueeze(-1),
                    activation_storage.view(normalized.dtype),
                    partials,
                    epochs,
                    out,
                    out if inject is None else inject,
                )
                leading_dims = (1, 1, 1, 1, 1, 0, 1, 1)
                return tuple(
                    from_dlpack(value.detach(), assumed_align=16).mark_layout_dynamic(
                        leading_dim=leading
                    )
                    for value, leading in zip(values, leading_dims)
                )

            def compile_plan(workers, rounds, up_clusters, down_token_parts):
                token_tail_overlap = _up_token_tail_overlap_tactic(
                    hc_count,
                    hidden_size,
                    lowrank,
                    n,
                    split_k,
                    m,
                    pipes,
                    reduction_groups,
                    workers,
                    rounds,
                    lp,
                    lb,
                    token_tile_batches,
                    up_clusters,
                    full_tiles,
                )
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "fused CuTe HC kernel plan is not initialized for CUDA graph "
                        "capture; warm up this variant before capture"
                    )
                kernel = FusedGatedResidualKernel(
                    hc_count=hc_count,
                    hidden_size=hidden_size,
                    lowrank=lowrank,
                    up_k=_up_k_tactic(hc_count, hidden_size, lowrank, n, split_k),
                    down_x_cache_mode=_down_x_cache_mode_tactic(
                        hc_count,
                        hidden_size,
                        lowrank,
                        n,
                        split_k,
                        workers,
                        rounds,
                        lp,
                        lb,
                        token_tile_batches,
                        up_clusters,
                        full_tiles,
                    ),
                    down_k_order=_down_k_order_tactic(
                        hc_count, hidden_size, lowrank, n, split_k
                    ),
                    projection_tile=m,
                    token_tile=n,
                    token_major_up=_token_major_up_tactic(
                        hc_count, hidden_size, lowrank, n
                    ),
                    up_output_parts=_up_output_parts_tactic(
                        hc_count, hidden_size, lowrank, n
                    ),
                    up_token_parts=_up_token_parts_tactic(
                        hc_count, hidden_size, lowrank, n
                    ),
                    up_stage_counts=_up_stage_counts_tactic(
                        hc_count, hidden_size, lowrank, n
                    ),
                    rotate_up_k=_rotate_up_k_tactic(hc_count, hidden_size, lowrank, n),
                    epilogue_threads=min(
                        _epilogue_threads(n, down_token_parts),
                        256 if pipes > 1 else 512,
                    ),
                    down_token_parts=down_token_parts,
                    projection_rows=projection_rows,
                    partial_stride=((projection_rows + 31) // 32) * 32,
                    split_k=split_k,
                    reduction_groups=reduction_groups,
                    projection_tiles=lp,
                    batch_tiles=lb,
                    token_tile_batches=token_tile_batches,
                    workers=workers,
                    up_clusters=up_clusters,
                    stages=stages,
                    pin_up_activation=pin,
                    reuse_down_storage=reuse,
                    final_tile=f,
                    rounds=rounds,
                    use_pdl=enable_pdl,
                    scale=projection_scale,
                    weights_independent=weights_independent,
                    evict_up_weights_first=_evict_up_weights_first_tactic(
                        hc_count, hidden_size, lowrank, n, split_k
                    ),
                    evict_down_weights_first=_evict_down_weights_first_tactic(
                        hc_count,
                        hidden_size,
                        lowrank,
                        n,
                        split_k,
                        m,
                        pipes,
                        reduction_groups,
                        workers,
                        rounds,
                        lp,
                        lb,
                        token_tile_batches,
                        up_clusters,
                    ),
                    single_tile=single_tile,
                    full_tiles=full_tiles,
                    pipelines_per_cta=pipes,
                    up_columns=up_columns,
                    pipeline_shared_budget=shared_budget,
                    down_pair_reduction="auto",
                    down_producer_mode="auto",
                    up_activation_ready_mode="auto",
                    up_l2_prefetch_k=_up_l2_prefetch_k(split_k, reuse),
                    up_sigmoid_mode=_up_sigmoid_mode_tactic(
                        hc_count,
                        hidden_size,
                        lowrank,
                        n,
                        split_k,
                        m,
                        pipes,
                        reduction_groups,
                        workers,
                        rounds,
                        lp,
                        lb,
                        token_tile_batches,
                        up_clusters,
                        full_tiles,
                    ),
                    up_token_tail_overlap=token_tail_overlap,
                )
                compiled = cute_ext.compile(
                    kernel, *operands_for(kernel, False), stream
                )
                return kernel, compiled

            def capacity_for(plan_key, plan, validate_grid):
                kernel, compiled = plan
                capacity_key = (stream_id, plan_key)
                capacity = _CAPACITIES.get(capacity_key)
                if capacity is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "fused CuTe HC occupancy is not initialized for CUDA "
                            "graph capture; warm up on the capture stream before "
                            "capture"
                        )
                    with _CACHE_LOCK:
                        capacity = _CAPACITIES.get(capacity_key)
                        if capacity is None:
                            capacity = _capacity(
                                compiled, kernel, normalized.device, stream
                            )
                            _CAPACITIES[capacity_key] = capacity
                required = kernel.physical_clusters * (
                    kernel.workers if kernel.clusters > 1 else 1
                )
                if validate_grid and required > capacity:
                    raise RuntimeError(
                        "Compiled fused HC launch exceeds cluster capacity"
                    )
                return capacity

            def plan_for(workers, rounds, up_clusters, down_token_parts):
                plan_key = (*static_key, workers, rounds, up_clusters, down_token_parts)
                plan = _PLANS.get(plan_key)
                if plan is None:
                    with _CACHE_LOCK:
                        plan = _PLANS.get(plan_key)
                        if plan is None:
                            plan = compile_plan(
                                workers, rounds, up_clusters, down_token_parts
                            )
                            _PLANS[plan_key] = plan
                return plan_key, plan

            probe_key, probe = plan_for(1, 1, 0, 1)
            probe_capacity = capacity_for(probe_key, probe, True)
            down_token_parts = 1
            if (
                single_tile
                and n >= 16
                and projection_rows > 6 * m
                and 2 * probe[0].clusters <= probe_capacity
            ):
                # Partition only Down's independent token outputs. Up keeps the
                # full native token tile and its weight/activation reuse.
                partition_key, partition = plan_for(1, 1, 0, 2)
                partition_capacity = capacity_for(partition_key, partition, False)
                if partition[0].grid_clusters <= partition_capacity:
                    probe_key, probe = partition_key, partition
                    probe_capacity = partition_capacity
                    down_token_parts = 2
            workers = 1 if single_tile else probe_capacity // probe[0].physical_clusters
            plan = probe
            if single_tile and probe[0].clusters > 1:
                geometry = probe[0]
                max_clusters = min(
                    probe_capacity,
                    (geometry.hidden_tiles + split_k - 1) // split_k,
                )
                old_steps = (
                    geometry.hidden_tiles + geometry.group_ctas - 1
                ) // geometry.group_ctas
                new_ctas = max_clusters * split_k
                new_steps = (geometry.hidden_tiles + new_ctas - 1) // new_ctas
                if max_clusters > geometry.clusters and new_steps < old_steps:
                    extra = max_clusters - geometry.clusters
                    extra_key, plan = plan_for(1, 1, extra, down_token_parts)
                    capacity_for(extra_key, plan, True)
            if workers > 1:
                worker_key, plan = plan_for(workers, 1, 0, down_token_parts)
                capacity_for(worker_key, plan, True)
            kernel, compiled = plan
            rows_per_round = n * lb * kernel.token_tile_batches * kernel.workers
            rounds = (
                (rows + rows_per_round - 1) // rows_per_round
                if kernel.clusters > 1
                else 1
            )
            if rounds > 1:
                # Bucket by scheduling rounds, not exact rows. Static loop bounds
                # preserve register reuse across the pipeline's warp roles.
                round_key, plan = plan_for(
                    kernel.workers, rounds, kernel.up_clusters, kernel.down_token_parts
                )
                capacity_for(round_key, plan, True)
                kernel, compiled = plan
            compiled(*operands_for(kernel, True), stream)
        return out, inject
