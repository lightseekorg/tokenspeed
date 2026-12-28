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

"""Communication ops for distributed communication.

All ops require explicit group (tuple of ranks) and rank parameters.
Groups are looked up from pg_manager internally via comm_backend.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import torch
import torch.distributed
from tokenspeed_kernel.ops.communication import (
    DeferredExpertRows,
    allgather_dual_rmsnorm,
    allreduce_residual_rmsnorm,
)
from tokenspeed_kernel.ops.communication import (
    prepare_allreduce_fusion as kernel_prepare_allreduce_fusion,
)
from tokenspeed_kernel.ops.communication import (
    prepare_quantized_allreduce_residual_rmsnorm,
    quantized_allreduce_residual_rmsnorm_heap_bytes,
    reducescatter_residual_rmsnorm,
)
from tokenspeed_kernel.ops.quantization import MXFP8Rows

from tokenspeed.runtime.distributed.comm_backend import (
    CommBackend,
    CommWork,
    Group,
    get_global_backend,
)
from tokenspeed.runtime.distributed.comm_backend.base import PeerScores, ScoreGather
from tokenspeed.runtime.distributed.comm_backend.projection import (
    ProjectionSpec,
    ProjectionWorkspace,
)
from tokenspeed.runtime.distributed.comm_backend.trtllm_allreduce import (  # noqa: F401
    MAX_ONESHOT_BYTES as COMM_ONESHOT_MAX_BYTES,
)
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.workspace import WorkspacePool


def _get_process_group(group: Group):
    return pg_manager.get_device_process_group(group)


# ---------------------------------------------------------------------------
# Fusion parameters
# ---------------------------------------------------------------------------


class FusionOp(IntEnum):
    """What post-communication fusion to apply."""

    NONE = 0
    # all_reduce + residual_add + RMSNorm
    RESIDUAL_RMS_NORM = 1
    # reduce_scatter + residual_add + RMSNorm
    RS_RESIDUAL_RMS_NORM = 2
    # all_gather + dual RMSNorm (for MLA)
    AG_DUAL_RMS_NORM = 3


@dataclass
class FusionParams:
    """Optional fusion context passed to fused comm_ops functions.

    Not all fields are used by every ``FusionOp``. Only the relevant
    subset is accessed.
    """

    fusion_op: FusionOp = FusionOp.NONE

    # --- For RESIDUAL_RMS_NORM / RS_RESIDUAL_RMS_NORM ---
    residual: torch.Tensor | None = None
    norm_weight: torch.Tensor | None = None
    eps: float = 1e-6

    # --- For AG_DUAL_RMS_NORM ---
    norm_weight_2: torch.Tensor | None = None
    eps_2: float = 1e-6

    # --- For reduce-scatter fusion ---
    add_in: torch.Tensor | None = None
    residual_reduce_scattered: bool = False
    has_partial_norm_out: bool = False

    # --- Shared by RESIDUAL_RMS_NORM / RS_RESIDUAL_RMS_NORM / AG_DUAL_RMS_NORM ---
    max_token_num: int = 0

    # --- For FP8 block quantization ---
    block_quant_fp8: bool = False

    # --- General ---
    total_num_tokens: int = 0
    trigger_completion_at_end: bool = False
    fp32_acc: bool = False
    max_sm_to_use: int | None = None


# ---------------------------------------------------------------------------
# Basic primitives
# ---------------------------------------------------------------------------


def prepare_projection_collectives(
    spec: ProjectionSpec,
    backend: CommBackend | None,
    scratch_pool: "WorkspacePool | None" = None,
) -> ProjectionWorkspace:
    """Collectively allocate bounded projection scratch before graph capture.

    The backend owns optimized selection, padding, layout conversion and
    fallbacks. Callers may share the result across sequential same-spec layers,
    but never across concurrently executing streams or models. Execute with
    the same backend used to prepare the workspace; None selects the global
    backend, as for ordinary collectives. An optional frozen, model-private
    scratch_pool shares generic buffers across serialized projections; borrowed
    intermediates expire when another projection starts using that pool.
    """
    pg_manager.init_process_group(spec.group, backend=None)
    if backend is None:
        backend = get_global_backend()
    return backend.prepare_projection(spec, scratch_pool)


def try_fused_dp_column_linear(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor | None,
    owner_rows: tuple[int, ...],
    out: torch.Tensor,
    workspace: ProjectionWorkspace,
    backend: CommBackend | None,
) -> bool:
    """Attempt a fused DP column-parallel linear operation on locally owned rows.

    Fuses input all-gather, quantization, GEMM, and inverse all-to-all so each
    owner receives all output channels for its own input rows.

    Args:
        tensor: Full input channels for this owner's physical token rows.
        weight: Local output-channel shard of the linear weight.
        weight_scales: Block-FP8 weight scales, or None for unsupported formats.
        owner_rows: Physical counts in subgroup order, including graph padding.
        out: Destination for this owner's complete output channels.
        workspace: Collectively prepared scratch for this linear operation.
        backend: Backend used to prepare the workspace; None selects the global
            backend.

    Returns:
        True when the fused operation wrote out. False leaves out untouched so
        the caller can run the ordinary all-gather, GEMM, and all-to-all path.
        Invalid inputs and execution failures remain visible.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.try_fused_dp_column_linear(
        tensor, weight, weight_scales, owner_rows, out, workspace
    )


def try_fused_dp_row_linear(
    tensor: torch.Tensor,
    input_scales: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scales: torch.Tensor | None,
    owner_rows: tuple[int, ...],
    out: torch.Tensor,
    workspace: ProjectionWorkspace,
    backend: CommBackend | None,
) -> bool:
    """Attempt a fused DP row-parallel linear operation on locally owned rows.

    Fuses input all-to-all, quantization, GEMM, and reduce-scatter so each
    owner receives all output channels for its own input rows.

    Args:
        tensor: Full input channels for this owner's physical token rows.
        input_scales: FP32 per-128 scales for E4M3 input, or None for BF16.
        weight: Local input-channel shard of the linear weight.
        weight_scales: Block-FP8 weight scales, or None for unsupported formats.
        owner_rows: Physical counts in subgroup order, including graph padding.
        out: Caller-owned destination for this owner's complete output channels.
        workspace: Collectively prepared scratch for this linear operation.
        backend: Backend used to prepare the workspace; None selects the global
            backend.

    Returns:
        True when the fused operation wrote out. False leaves out untouched so
        the caller can run the ordinary all-to-all, GEMM, and reduce-scatter path.
        Invalid inputs and execution failures remain visible.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.try_fused_dp_row_linear(
        tensor, input_scales, weight, weight_scales, owner_rows, out, workspace
    )


def projection_all_gather(
    tensor: torch.Tensor,
    rows: int,
    quantize: bool,
    workspace: ProjectionWorkspace,
    backend: CommBackend | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Gather padded owner rows into borrowed activations and optional FP8 scales.

    rows is the physical per-owner extent. quantize permits fused 1x128 FP8
    quantization with MN-major scales; unsupported paths return ordinary
    activations and None so the Linear can use its usual GEMM.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.projection_all_gather(tensor, rows, quantize, workspace)


def projection_gather_mm(
    tensor: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: ProjectionWorkspace,
    backend: CommBackend | None,
) -> torch.Tensor:
    """Gather every owner's rows and project them through this rank's weight shard.

    Args:
        tensor: This owner's ``[local_rows, K]`` rows, ``local_rows <= rows``.
        rows: Physical per-owner extent, the same on every rank.
        weight: This rank's unquantized ``[N / TP, K]`` output shard.
        out: Caller-owned ``[TP * rows, N / TP]`` destination; owner ``p``'s
            rows land at ``[p * rows, (p + 1) * rows)``, with zero rows for its
            padding.
        workspace: A collectively prepared ``gather`` projection workspace.
        backend: Backend used to prepare the workspace; None selects the global
            backend.

    Returns:
        out.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.projection_gather_mm(tensor, rows, weight, out, workspace)


def projection_mm_reduce_scatter(
    tensor: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    workspace: ProjectionWorkspace,
    backend: CommBackend | None,
) -> torch.Tensor:
    """Project all rows through this rank's weight shard and sum every rank's
    partial into owner rows.

    Args:
        tensor: All ``[rows_total, K / TP]`` rows, ``rows_total <= TP * rows``;
            owner ``p`` owns rows ``[p * rows, (p + 1) * rows)``.
        rows: Physical per-owner extent, the same on every rank.
        weight: This rank's unquantized ``[N, K / TP]`` input shard.
        workspace: A collectively prepared ``scatter`` projection workspace.
        backend: Backend used to prepare the workspace; None selects the global
            backend.

    Returns:
        This owner's ``[rows, N]`` sums, owned by the caller.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.projection_mm_reduce_scatter(tensor, rows, weight, workspace)


def projection_mm_to_owners(
    tensor: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    workspace: ProjectionWorkspace,
    backend: CommBackend | None,
) -> torch.Tensor:
    """Project all rows through this rank's output shard and return this owner's
    rows with every rank's shard.

    Args:
        tensor: All ``[rows_total, K]`` rows, the same on every rank,
            ``rows_total <= TP * rows``; owner ``p`` owns rows
            ``[p * rows, (p + 1) * rows)``.
        rows: Physical per-owner extent, the same on every rank.
        weight: This rank's unquantized ``[N / TP, K]`` output shard.
        workspace: A collectively prepared ``transpose`` projection workspace.
        backend: Backend used to prepare the workspace; None selects the global
            backend.

    Returns:
        This owner's ``[rows, N]`` rows with zero padding rows, borrowed until
        the next projection.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.projection_mm_to_owners(tensor, rows, weight, workspace)


def projection_all_to_all(
    tensor: torch.Tensor,
    rows: int,
    inverse: bool,
    quantize: bool,
    out: torch.Tensor | None,
    workspace: ProjectionWorkspace,
    backend: CommBackend | None,
    *,
    input_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exchange token/channel axes, optionally fusing forward FP8 quantization.

    Forward maps [local_rows,K] to [TP*rows,K/TP] with zero owner padding.
    It requires out=None and returns borrowed output, optionally quantized to
    FP8 with 1x128 MN-major scales. Inverse maps [TP*rows,N/TP] to [rows,N],
    requires quantize=False and writes into caller-owned out; callers may
    retain it across later communication calls. For prequantized forward input,
    input_scales supplies FP32 per-128 scales; both are exchanged unchanged
    with inverse=False and quantize=False.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.projection_all_to_all(
        tensor, rows, inverse, quantize, out, workspace, input_scales=input_scales
    )


def acquire_projection_output(
    rows: int, workspace: ProjectionWorkspace, backend: CommBackend | None
) -> torch.Tensor:
    """Borrow a [TP*rows,N] GEMM destination for the following ReduceScatter."""
    if backend is None:
        backend = get_global_backend()
    return backend.acquire_projection_output(rows, workspace)


def projection_reduce_scatter(
    tensor: torch.Tensor,
    rows: int,
    workspace: ProjectionWorkspace,
    backend: CommBackend | None,
) -> torch.Tensor:
    """Sum [TP*rows,N] partials into owned [rows,N] local outputs."""
    if backend is None:
        backend = get_global_backend()
    return backend.projection_reduce_scatter(tensor, rows, workspace)


def all_reduce(
    tensor: torch.Tensor | tuple[torch.Tensor, ...],
    group: Group,
    backend: CommBackend | None = None,
    op: torch.distributed.ReduceOp = torch.distributed.ReduceOp.SUM,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """All-reduce one tensor or independent tensors across a group."""
    if backend is None:
        backend = get_global_backend()
    return backend.all_reduce(tensor, group, op=op)


def supports_all_reduce_sconv(
    x: torch.Tensor, weight: torch.Tensor, group: Group
) -> bool:
    """Select ``all_reduce_sconv`` before scheduling the producer's all-reduce.

    x describes the producer's anticipated ``[T, H]`` partial (shape, dtype,
    device, contiguity) and weight the convolution's ``[H, W]`` taps; no
    values are read. The backend configuration and its workspace stay fixed
    between this query and execution.
    """
    return get_global_backend().supports_all_reduce_sconv(x, weight, group)


def all_reduce_sconv(
    x: torch.Tensor,
    weight: torch.Tensor,
    ring: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seq_idx: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    checkpoint: torch.Tensor,
    output_scale: float,
    group: Group,
) -> torch.Tensor:
    """Execute fusion selected by ``supports_all_reduce_sconv``: sum this
    rank's ``[T, H]`` partial x over group and convolve the sum as
    ``inkling_ring_sconv``'s decode kernel does (static taps, residual, no
    activation or live publish), updating the ring. The all-reduce releases
    the convolution before it ends, so the convolution's cold reads of its
    taps, ring and routing run under it. Returns the ``[T, H]`` convolution,
    bit for bit the all-reduce followed by the convolution.
    """
    return get_global_backend().all_reduce_sconv(
        x,
        weight,
        ring,
        cu_seqlens,
        seq_idx,
        cache_indices,
        has_initial_state,
        seq_lens,
        block_table,
        checkpoint,
        output_scale,
        group,
    )


def supports_all_reduce_mhc_norm(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    group: Group,
    *,
    routed_top_k: int | None = None,
) -> bool:
    """Select fusion before scheduling the producer's ordinary all-reduce.

    x describes the producer's anticipated output shape, dtype, device and
    layout, including CED narrowing and graph padding. The producer must honor
    that spec; HC residual/coefficient formats follow all_reduce_mhc_norm's
    contract. Backend configuration and the prepared workspace remain fixed
    between this query and execution. Only the shape, dtype, device and
    contiguity of norm_weight are inspected. It may be a producer norm with
    equivalent storage; execution uses the consumer's own weight and epsilon.
    With routed_top_k, require the reduction to finalize the routed experts.
    This query does not read tensor values, retain tensors or launch GPU work.
    """
    return get_global_backend().supports_all_reduce_mhc_norm(
        x, norm_weight, group, routed_top_k=routed_top_k
    )


def all_reduce_mhc_norm(
    x: torch.Tensor | DeferredExpertRows,
    residual,
    post,
    comb,
    pre,
    weight,
    eps,
    group: Group,
    *,
    fp8_out: MXFP8Rows | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fusion selected by supports_all_reduce_mhc_norm.

    x is a BF16 [T,H] contribution or admitted deferred expert rows.
    The latter can additionally write the normalized rows to fp8_out.
    residual is BF16 [T,4,H], post/pre FP32 [T,4], comb
    FP32 [T,4,4], and weight BF16 [H]. All tensors are contiguous and on the
    same CUDA device; eps is positive and group is the admitted prepared group.
    Returns updated residual and normalized input. Contract violations and
    execution errors propagate; this operation never requests a fallback.
    """
    return get_global_backend().all_reduce_mhc_norm(
        x, residual, post, comb, pre, weight, eps, group, fp8_out=fp8_out
    )


def defers_all_reduce_to_mhc_post() -> bool:
    """Whether a deferred producer all-reduce completes in all_reduce_mhc_post.

    See ``CommBackend.defers_all_reduce_to_mhc_post``.
    """
    return get_global_backend().defers_all_reduce_to_mhc_post()


def supports_all_reduce_mhc_post(x: torch.Tensor, group: Group) -> bool:
    """Select all_reduce_mhc_post before scheduling the producer's all-reduce.

    ``x`` describes the producer's anticipated [T, H] output. When this
    returns True, the producer leaves the reduction to its consumer's
    ``all_reduce_mhc_post``. Its output may be in ``acquire_all_reduce_outputs``
    memory (the prepared reduction) or in ordinary memory, optionally with an
    ``addend`` (a reduction that reads the partial locally).
    """
    return get_global_backend().supports_all_reduce_mhc_post(x, group)


def all_reduce_mhc_post(
    tensor: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
    addend: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fused all-reduce + hc=4 mHC post, or None if the backend has none.

    See ``CommBackend.all_reduce_mhc_post``. On None nothing has run, and the
    caller reduces ``tensor`` (plus ``addend``) and applies the post itself.
    """
    if backend is None:
        backend = get_global_backend()
    if addend is None:
        return backend.all_reduce_mhc_post(tensor, residual, post, comb, group)
    return backend.all_reduce_mhc_post(tensor, residual, post, comb, group, addend)


def prepare_all_reduce_lane(
    group: Group,
    hidden_dim: int,
    backend: CommBackend | None = None,
) -> bool:
    """Prepare a backend-owned one-shot lane for a wider fused reduction."""

    if backend is None:
        backend = get_global_backend()
    # No try/except: "backend can't do it" is already the base-class default
    # (returns False), and this call is COLLECTIVE — swallowing a real error
    # on one rank while peers succeed would leave the group disagreeing on
    # the lane width. Let real failures propagate loudly.
    return backend.prepare_all_reduce_lane(group, hidden_dim)


def prepare_token_rsag(
    group: Group, width: int, max_rows: int, backend: CommBackend | None = None
) -> bool:
    """Prepare backend-owned states for small token reduce-scatters and all-gathers.

    Collective: every rank of ``group`` calls in the same order with the same
    arguments, before cache planning and graph capture. ``token_reduce_scatter``,
    ``acquire_token_reduce_scatter_input`` and ``token_add3_all_gather`` then
    take the states for calls of at most ``max_rows`` rows per rank. The
    one-shot gather may send -0.0 as +0.0, so ``token_all_gather``, which moves
    bytes, keeps its routes; deterministic and batch-invariant collectives
    prepare nothing.

    Args:
        group: Global ranks of the collectives.
        width: Row width in elements.
        max_rows: Rows per rank the states serve, capped where the one-shot
            kernel's addressing ends; larger calls keep the ordinary token
            collectives.
        backend: Backend to prepare, or ``None`` for the global backend.

    Returns:
        Whether the backend prepared dedicated states.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.prepare_token_rsag(group, width, max_rows)


def prepare_shard_exchange(
    group: Group,
    channels: int,
    max_rows: int,
    dtype: torch.dtype,
    backend: CommBackend | None = None,
) -> bool:
    """Prepare a backend-owned exchange for even ``all_to_all_transpose`` /
    ``all_to_all_head_scatter`` calls before graph capture.

    Collective: every rank of ``group`` calls in the same order with the same
    arguments (layers do it at build time, like ``prepare_all_reduce_lane``).

    Args:
        group: Global ranks of the exchange.
        channels: The full feature width ``W * F_local`` of the exchanged rows.
        max_rows: Rows per rank the prepared exchange serves; larger calls
            and uneven row counts take the generic all-to-all.
        dtype: Element type of the exchanged rows.
        backend: Backend to prepare, or ``None`` for the global backend.

    Returns:
        Whether the backend prepared a dedicated exchange.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.prepare_shard_exchange(group, channels, max_rows, dtype)


def prepare_small_exchange(
    group: Group,
    cap_bytes: int,
    float_cap_bytes: int,
    score_cap_bytes: int,
    timeout_ns: int,
    backend: CommBackend | None = None,
) -> bool:
    """Prepare a one-hop exchange for small payloads before graph capture.

    It serves ``all_gather_single``, ``all_gather`` and equal-split
    ``all_to_all_single`` calls, and :func:`all_gather_float_words_single`
    calls of up to ``float_cap_bytes`` per rank.

    Collective: every rank of ``group`` calls in the same order with the same
    arguments. Larger or unaligned calls keep the generic collectives.

    Args:
        group: Global ranks of the exchange.
        cap_bytes: Largest per-rank payload the exchange serves, a multiple of 16.
        float_cap_bytes: Largest per-rank float-word gather it serves, a
            multiple of 16, or 0 for none.
        score_cap_bytes: Largest :func:`owned_scores` region it lends, a
            multiple of 16, or 0 for none.
        timeout_ns: Bound of every in-kernel wait for a peer.
        backend: Backend to prepare, or ``None`` for the global backend.

    Returns:
        Whether the backend prepared a dedicated exchange.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.prepare_small_exchange(
        group, cap_bytes, float_cap_bytes, score_cap_bytes, timeout_ns
    )


def owned_scores(
    nbytes: int, group: Group, backend: CommBackend | None = None
) -> PeerScores | None:
    """A region of ``nbytes`` per rank that every rank of ``group`` reads in
    place, as this rank's bytes and every rank's region address, or None
    where the backend lends none (see ``CommBackend.owned_scores``)."""
    if backend is None:
        backend = get_global_backend()
    return backend.owned_scores(nbytes, group)


def reserve_pull_exchange(
    group: Group, max_bytes: int, backend: CommBackend | None = None
) -> None:
    """Reserve what :func:`prepare_pull_exchange` takes for ``group``; call
    before the backend's shared buffers exist (the communication
    preparation's first collective creates them)."""
    if backend is None:
        backend = get_global_backend()
    backend.reserve_pull_exchange(group, max_bytes)


def prepare_pull_exchange(
    group: Group, max_bytes: int, backend: CommBackend | None = None
) -> bool:
    """Prepare ``group``'s exchange of lent inputs before graph capture.

    Inputs of up to ``max_bytes`` per rank that :func:`acquire_exchange_input`
    lends are then pulled in place, in one hop, by :func:`all_gather_single`
    and even :func:`all_to_all_single` (see :func:`lends_exchange_input`).
    Collective: every rank of ``group`` calls in the same order with the same
    arguments, after :func:`reserve_pull_exchange`.

    Returns:
        Whether the group lends inputs of ``max_bytes``.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.prepare_pull_exchange(group, max_bytes)


def lends_exchange_input(
    nbytes: int, group: Group, backend: CommBackend | None = None
) -> bool:
    """Whether :func:`acquire_exchange_input` of ``nbytes`` lends storage the
    group's exchanges pull in place: a producer that writes elsewhere copies
    into it only then. Host values only, alike on every rank of ``group``."""
    if backend is None:
        backend = get_global_backend()
    return backend.lends_exchange_input(nbytes, group)


def prepare_broadcast(
    group: Group,
    cap_bytes: int,
    timeout_ns: int,
    backend: CommBackend | None,
) -> bool:
    """Prepare a one-hop ``broadcast_from_first_rank`` before graph capture.

    Collective: every rank of ``group`` calls in the same order with the same
    arguments. Larger calls and calls of partial 32-bit words keep the generic
    broadcast.

    Args:
        group: Global ranks of the broadcast; ``group[0]`` sends.
        cap_bytes: Largest payload the broadcast serves, a multiple of 16.
        timeout_ns: Bound of every in-kernel wait for a peer.
        backend: Backend to prepare, or ``None`` for the global backend.

    Returns:
        Whether the backend prepared a dedicated broadcast.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.prepare_broadcast(group, cap_bytes, timeout_ns)


def prepare_all_reduce_buffers(
    group: Group,
    *,
    staged_max_numel: int,
    producer_direct_max_numel: int,
    dtype: torch.dtype,
    backend: CommBackend | None,
) -> bool:
    """Ask the active backend to allocate all-reduce buffers before cache planning.

    Args:
        group: Global ranks participating in the reductions.
        staged_max_numel: Maximum ordinary all-reduce payload in elements.
        producer_direct_max_numel: Maximum producer-direct payload in elements.
        dtype: Element type shared by the prepared paths.
        backend: Backend to prepare, or ``None`` to use the global backend.

    Returns:
        Whether the active backend prepared the requested buffers.
    """

    if backend is None:
        backend = get_global_backend()
    return backend.prepare_all_reduce_buffers(
        group,
        staged_max_numel=staged_max_numel,
        producer_direct_max_numel=producer_direct_max_numel,
        dtype=dtype,
    )


def prepare_all_reduce_runtime(
    groups: tuple[Group, ...],
    dtype: torch.dtype,
    backend: CommBackend | None,
) -> bool:
    """Prepare ordinary reductions before profiling memory or capturing graphs.

    Args:
        groups: Shared device groups in collective preparation order.
        dtype: Model activation dtype.
        backend: Backend to prepare, or None for the configured global backend.

    Returns:
        Whether any group has a prepared ordinary all-reduce implementation.
    """
    if backend is None:
        backend = get_global_backend()
    prepared = False
    for group in groups:
        prepared = backend.prepare_all_reduce_runtime(group, dtype) or prepared
    return prepared


def reserve_lamport_two_shot(
    group: Group, max_numel: int, dtype: torch.dtype, backend: CommBackend | None
) -> None:
    """Reserve what :func:`prepare_lamport_two_shot` takes for ``group``; call
    before the backend's shared buffers exist (the first communication
    preparation creates them)."""
    if backend is None:
        backend = get_global_backend()
    backend.reserve_lamport_two_shot(group, max_numel, dtype)


def prepare_lamport_two_shot(
    group: Group, max_numel: int, dtype: torch.dtype, backend: CommBackend | None
) -> bool:
    """Prepare ``group``'s Lamport two-shot all-reduce before graph capture.

    Payloads of up to ``max_numel`` elements then take it: producer-direct
    outputs (:func:`all_reduce`) and :func:`all_reduce_mhc_post`, whose
    partial may then be in ordinary memory too. Collective: every rank of
    ``group`` calls it in the same order with the same arguments, after
    :func:`reserve_lamport_two_shot`.

    Args:
        group: Global ranks of the reductions.
        max_numel: Most elements one reduction carries.
        dtype: Element type of the reductions.
        backend: Backend to prepare, or None for the configured global backend.

    Returns:
        Whether the group's Lamport two-shot serves ``max_numel`` elements;
        False keeps the group's other reductions.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.prepare_lamport_two_shot(group, max_numel, dtype)


def prepare_word_max(group: Group, max_rows: int, backend: CommBackend | None) -> bool:
    """Prepare ``group``'s all-reduce MAX of int64 words before graph capture.

    The greedy argmax over a vocab-sharded LM head reduces one packed key per
    sampled row (``VocabParallelArgmax``); with the word MAX prepared that is
    one launch (``CommBackend.try_word_max``) instead of an all-reduce MAX.
    Collective over ``group``.

    Args:
        group: The LM head's tensor-parallel group.
        max_rows: Most rows one argmax reduces.
        backend: Backend to prepare, or None for the configured global backend.

    Returns:
        Whether the group's word MAX takes ``max_rows`` words.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.prepare_word_max(group, max_rows)


def prepare_all_reduce_fusion(
    group: Group,
    hidden_dim: int,
    max_token_num: int,
) -> bool:
    """Prepare fused all-reduce kernels before graph capture."""

    try:
        process_group = _get_process_group(group)
        return kernel_prepare_allreduce_fusion(
            rank=process_group.rank(),
            group=process_group,
            max_token_num=max_token_num,
            hidden_dim=hidden_dim,
        )
    except Exception:
        return False


# Elements per scale of the quantized fused all-reduce
# (--allreduce-quantization): the more accurate of the kernel's groups, and
# no slower than the other.
QUANTIZED_ALL_REDUCE_GROUP_SIZE = 32


def quantized_allreduce_selected(num_tokens: int) -> bool:
    """Whether a fused all-reduce + residual + RMSNorm of ``num_tokens`` rows
    reduces quantized payloads (``--allreduce-quantization``).

    The quantized kernel takes the rows past ``--comm-fusion-max-num-tokens``,
    where the exact fused kernels stop and the transfer dominates; every rank
    of the group decides alike from the row count. ``CommManager.should_fuse``
    and ``RMSNorm``'s fused forwards follow this one predicate.
    """
    # utils.env imports server_args, which imports this package.
    from tokenspeed.runtime.utils.env import global_server_args_dict

    return (
        global_server_args_dict["allreduce_quantization"] != "none"
        and num_tokens > global_server_args_dict["comm_fusion_max_num_tokens"]
    )


def reserve_quantized_allreduce(
    group: Group, hidden_dim: int, max_token_num: int
) -> None:
    """Reserve the Iris heap that ``prepare_quantized_allreduce`` takes for
    ``group`` and ``hidden_dim``, beside the reservations of other widths;
    call before the heap exists (the ordinary reductions' preparation
    creates it)."""
    from tokenspeed_kernel.ops.communication.iris import reserve_iris_heap

    reserve_iris_heap(
        f"quantized_allreduce_residual_rmsnorm{group}x{hidden_dim}",
        quantized_allreduce_residual_rmsnorm_heap_bytes(
            len(group), max_token_num, hidden_dim, QUANTIZED_ALL_REDUCE_GROUP_SIZE
        ),
    )


def prepare_quantized_allreduce(
    group: Group, hidden_dim: int, max_token_num: int, quantization: str
) -> None:
    """Prepare the quantized fused all-reduce of ``group`` before graph
    capture, on the heap ``reserve_quantized_allreduce`` reserved. Collective
    over ``group``.

    Raises:
        ValueError: No quantized kernel serves the group size and width.
    """
    from tokenspeed_kernel.ops.communication.iris import create_iris_heap

    # Creates the heap, with the reservation, where no earlier preparation
    # did (the ordinary reductions' usually has).
    create_iris_heap()
    process_group = _get_process_group(group)
    prepare_quantized_allreduce_residual_rmsnorm(
        rank=process_group.rank(),
        group=process_group,
        max_token_num=max_token_num,
        hidden_dim=hidden_dim,
        quantization=quantization,
        group_size=QUANTIZED_ALL_REDUCE_GROUP_SIZE,
    )


def can_acquire_all_reduce_outputs(
    shapes: tuple[tuple[int, ...], ...],
    like: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
    op: torch.distributed.ReduceOp = torch.distributed.ReduceOp.SUM,
) -> bool:
    """Whether ``acquire_all_reduce_outputs`` returns producer-direct memory.

    ``acquire_all_reduce_outputs`` always returns writable buffers, falling
    back to ordinary allocations the collective has to stage. Ask here when the
    buffers are only worth taking if the reduction consumes them in place.

    This is COLLECTIVE in the same sense the acquire is: every rank of
    ``group`` must call it with identical arguments, or the group will disagree
    on which collective the tail runs.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.can_acquire_all_reduce_outputs(shapes, like, group, op=op)


def acquire_all_reduce_outputs(
    shapes: tuple[tuple[int, ...], ...],
    like: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
    op: torch.distributed.ReduceOp = torch.distributed.ReduceOp.SUM,
) -> tuple[torch.Tensor, ...]:
    """Acquire writable producer outputs for a later all-reduce.

    This function does not launch a collective. Fill the returned outputs,
    then pass them to ``all_reduce``.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.acquire_all_reduce_outputs(shapes, like, group, op=op)


def acquire_exchange_input(
    nbytes: int,
    like: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
) -> torch.Tensor:
    """Acquire ``nbytes`` (uint8) for a producer to fill, then send with
    :func:`all_gather_single`, an even :func:`all_to_all_single` or
    :func:`try_combine_records`. Launches nothing.

    A backend that pulls inputs in place lends its storage, which the next
    such exchange's producer may overwrite: fill and exchange it before
    acquiring again. Every rank of ``group`` asks for the same size.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.acquire_exchange_input(nbytes, like, group)


def try_combine_records(
    records: torch.Tensor,
    group: Group,
    *,
    head_dim: int,
    partial_dtype: torch.dtype,
    output_dtype: torch.dtype,
    backend: CommBackend | None = None,
) -> torch.Tensor | None:
    """Exchange DCP attention ``records`` (int32 ``[len(group), tokens,
    local_heads, words + 1]``, row ``r`` for group rank ``r``) and combine
    this rank's in one step, as ``CommBackend.try_combine_records``; None
    where the backend has no such step."""
    if backend is None:
        backend = get_global_backend()
    return backend.try_combine_records(
        records,
        group,
        head_dim=head_dim,
        partial_dtype=partial_dtype,
        output_dtype=output_dtype,
    )


def score_gather_takes_rider(
    rows: int,
    score_row_bytes: int,
    rider_row_bytes: int,
    group: Group,
    backend: CommBackend | None = None,
) -> bool:
    """Whether :func:`prepare_score_gather` should carry a rider of
    ``rider_row_bytes`` per row, as ``CommBackend.score_gather_takes_rider``.
    Host values only."""
    if backend is None:
        backend = get_global_backend()
    return backend.score_gather_takes_rider(
        rows, score_row_bytes, rider_row_bytes, group
    )


def supports_gather_owned_topk(
    rows: int,
    topk: int,
    group: Group,
    rider_bytes: int,
    backend: CommBackend | None = None,
) -> bool:
    """Whether the group can run :func:`gather_owned_topk` on ``rows`` rows of
    ``topk`` local candidates, each with ``rider_bytes`` of rider, as
    ``CommBackend.supports_gather_owned_topk``. Host values only."""
    if backend is None:
        backend = get_global_backend()
    return backend.supports_gather_owned_topk(rows, topk, group, rider_bytes)


def gather_owned_topk(
    scores: torch.Tensor,
    positions: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    group: Group,
    *,
    page_size: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    rider: torch.Tensor | None = None,
    gathered_rider: torch.Tensor | None = None,
    backend: CommBackend | None = None,
) -> None:
    """This rank's share of the global top-k over ``group``'s local
    candidates as local slots, without gathering the scores, and every
    rank's ``rider`` rows; see ``CommBackend.gather_owned_topk``."""
    if backend is None:
        backend = get_global_backend()
    backend.gather_owned_topk(
        scores,
        positions,
        local_page_table,
        query_requests,
        group,
        page_size=page_size,
        out=out,
        lens_out=lens_out,
        rider=rider,
        gathered_rider=gathered_rider,
    )


def all_gather(
    tensor: torch.Tensor,
    group: Group,
    dim: int = -1,
    backend: CommBackend | None = None,
) -> torch.Tensor:
    """All-gather the tensor across the given communication group."""
    if backend is None:
        backend = get_global_backend()
    return backend.all_gather(tensor, group, dim)


def all_gather_single(
    output: torch.Tensor,
    input: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
) -> None:
    """All-gather input into a pre-allocated output buffer."""
    if backend is None:
        backend = get_global_backend()
    backend.all_gather_single(output, input, group)


def all_gather_float_words_single(
    output: torch.Tensor,
    input: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
) -> None:
    """All-gather float words (FP32, BF16 pairs, or E4M3 bytes) into ``output``.

    As :func:`all_gather_single`, except that a NaN word may come back with
    other NaN bits, which lets a prepared one-hop exchange send the words as
    themselves.
    """
    if backend is None:
        backend = get_global_backend()
    backend.all_gather_float_words_single(output, input, group)


def prepare_score_gather(
    shape: tuple[int, int],
    dtype: torch.dtype,
    like: torch.Tensor,
    group: Group,
    query: torch.Tensor | None,
) -> tuple[torch.Tensor, ScoreGather]:
    """Reserve score rows and defer the joint gather until both producers finish."""
    return get_global_backend().prepare_score_gather(shape, dtype, like, group, query)


def all_gather_single_async(
    output: torch.Tensor,
    input: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
) -> CommWork:
    """Start :func:`all_gather_single` and return its work; ``wait()`` on it
    orders the current stream after the collective. To overlap the shared
    collectives over the same ranks, pass a backend on named process groups
    (``CommBackend.for_named_groups``): collectives sharing a communicator
    run in issue order."""
    if backend is None:
        backend = get_global_backend()
    return backend.all_gather_single_async(output, input, group)


def reduce_scatter(
    tensor: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
) -> torch.Tensor:
    """Reduce-scatter the tensor across the given communication group."""
    if backend is None:
        backend = get_global_backend()
    return backend.reduce_scatter(tensor, group)


def all_to_all_single(
    output: torch.Tensor,
    input: torch.Tensor,
    group: Group,
    backend: CommBackend | None = None,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
) -> None:
    """All-to-all along dim 0 into a pre-allocated output buffer.

    Without split sizes the exchange is even; see
    ``CommBackend.all_to_all_single`` for the uneven form.
    """
    if backend is None:
        backend = get_global_backend()
    backend.all_to_all_single(
        output,
        input,
        group,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
    )


def _check_split_sizes(split_sizes: list[int], group: Group, rows: int) -> None:
    if len(split_sizes) != len(group):
        raise ValueError(
            f"expected one row count per rank of a {len(group)}-rank group, got "
            f"{len(split_sizes)}"
        )
    if any(count < 0 for count in split_sizes):
        raise ValueError(f"row counts must be non-negative, got {split_sizes}")
    if sum(split_sizes) != rows:
        raise ValueError(
            f"row counts {split_sizes} sum to {sum(split_sizes)}, but the tensor "
            f"has {rows} rows"
        )


def all_to_all_transpose(
    x: torch.Tensor,
    group: Group,
    input_split_sizes: list[int],
    backend: CommBackend | None = None,
    *,
    return_untransposed: bool = False,
) -> torch.Tensor:
    """Exchange token shards for feature shards across ``group``.

    ``x`` is ``[T_full, F_local]``: this rank's feature shard of every rank's
    tokens, rows rank-major (``input_split_sizes[i]`` rows belong to the
    group's ``i``-th rank). The result is ``[T_own, W * F_local]``: this
    rank's own tokens with the feature shards of all ``W`` ranks concatenated
    in rank order. Pure data movement, so the bytes do not depend on the row
    counts. A rank may own zero rows.

    When ``return_untransposed=True`` and ``world_size > 1`` with non-empty
    input on the ``all_to_all_single`` path, returns the zero-copy transposed
    view ``[T_own, W, F_local]`` directly over the all-to-all receive buffer,
    skipping the layout-copy transpose kernel for consumers that read
    rank-sharded tiles natively. When the backend serves the exchange via
    ``try_shard_exchange`` (decided solely from group-wide facts so all ranks
    enter the same collective path), a 2-D tensor is returned.
    """
    if x.dim() != 2:
        raise ValueError(f"all_to_all_transpose takes a 2-D tensor, got {x.dim()}-D")
    world_size = len(group)
    _check_split_sizes(input_split_sizes, group, x.shape[0])
    if world_size == 1:
        return x
    rows = input_split_sizes[group.index(torch.distributed.get_rank())]
    width = x.shape[1]
    if x.shape[0] == 0:
        # Nothing to move for the whole group (every rank reads the same
        # counts, so every rank skips the collective together).
        return x.new_empty(0, world_size * width)
    if backend is None:
        backend = get_global_backend()
    if all(count == rows for count in input_split_sizes):
        exchanged = backend.try_shard_exchange(x, group, inverse=True)
        if exchanged is not None:
            return exchanged
    received = x.new_empty(world_size * rows, width)
    all_to_all_single(
        received,
        x.contiguous(),
        group,
        backend=backend,
        output_split_sizes=[rows] * world_size,
        input_split_sizes=input_split_sizes,
    )
    # Received chunk i is rank i's feature shard of my rows.
    view_3d = received.view(world_size, rows, width).transpose(0, 1)
    if return_untransposed:
        return view_3d
    return view_3d.reshape(rows, world_size * width)


def all_to_all_head_scatter(
    x: torch.Tensor,
    group: Group,
    output_split_sizes: list[int],
    backend: CommBackend | None = None,
) -> torch.Tensor:
    """Inverse of ``all_to_all_transpose`` for per-head activations.

    ``x`` is ``[T_own, W * H_local, D]``: this rank's own tokens with every
    rank's head block in rank order. The result is ``[T_full, H_local, D]``:
    this rank's head block of every rank's tokens, rows rank-major
    (``output_split_sizes[i]`` rows from the group's ``i``-th rank). Pure data
    movement; a rank may own zero rows.
    """
    if x.dim() != 3:
        raise ValueError(
            f"all_to_all_head_scatter takes a [tokens, heads, dim] tensor, got "
            f"{x.dim()}-D"
        )
    world_size = len(group)
    if x.shape[1] % world_size:
        raise ValueError(
            f"{x.shape[1]} heads do not split over {world_size} ranks evenly"
        )
    rows_full = sum(output_split_sizes)
    _check_split_sizes(output_split_sizes, group, rows_full)
    if world_size == 1:
        return x
    rows_own, heads, dim = x.shape
    heads_local = heads // world_size
    if output_split_sizes[group.index(torch.distributed.get_rank())] != rows_own:
        raise ValueError(
            f"this rank owns {rows_own} rows but the row counts "
            f"{output_split_sizes} give it "
            f"{output_split_sizes[group.index(torch.distributed.get_rank())]}"
        )
    if rows_full == 0:
        # Nothing to move for the whole group; every rank skips together.
        return x.new_empty(0, heads_local, dim)
    if backend is None:
        backend = get_global_backend()
    if all(count == rows_own for count in output_split_sizes):
        exchanged = backend.try_shard_exchange(
            x.reshape(rows_own, heads * dim), group, inverse=False
        )
        if exchanged is not None:
            return exchanged.view(rows_full, heads_local, dim)
    # Head block i (destined for rank i) becomes send chunk i.
    sent = (
        x.view(rows_own, world_size, heads_local * dim)
        .transpose(0, 1)
        .reshape(world_size * rows_own, heads_local * dim)
    )
    received = x.new_empty(rows_full, heads_local * dim)
    all_to_all_single(
        received,
        sent,
        group,
        backend=backend,
        output_split_sizes=output_split_sizes,
        input_split_sizes=[rows_own] * world_size,
    )
    return received.view(rows_full, heads_local, dim)


# ---------------------------------------------------------------------------
# Fused ops (comm + residual + norm)
# ---------------------------------------------------------------------------


def fused_all_reduce(
    tensor: torch.Tensor,
    rank: int,
    group: Group,
    backend: CommBackend | None = None,
    fusion_params: FusionParams | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """All-reduce with optional fused residual + RMSNorm."""
    if backend is None:
        backend = get_global_backend()

    if fusion_params is None or fusion_params.fusion_op == FusionOp.NONE:
        return backend.all_reduce(tensor, group)

    if fusion_params.fusion_op == FusionOp.RESIDUAL_RMS_NORM:
        return allreduce_residual_rmsnorm(
            input_tensor=tensor,
            residual=fusion_params.residual,
            weight=fusion_params.norm_weight,
            rank=rank,
            group=_get_process_group(group),
            eps=fusion_params.eps,
            fp32_acc=fusion_params.fp32_acc,
            block_quant_fp8=fusion_params.block_quant_fp8,
            residual_reduce_scattered=fusion_params.residual_reduce_scattered,
            has_partial_norm_out=fusion_params.has_partial_norm_out,
            trigger_completion_at_end=fusion_params.trigger_completion_at_end,
            max_sm_to_use=fusion_params.max_sm_to_use,
        )

    raise ValueError(
        f"Unsupported fusion_op {fusion_params.fusion_op} for fused_all_reduce"
    )


def fused_reduce_scatter(
    tensor: torch.Tensor,
    rank: int,
    group: Group,
    backend: CommBackend | None = None,
    fusion_params: FusionParams | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Reduce-scatter with optional fused residual + RMSNorm."""
    if backend is None:
        backend = get_global_backend()

    if fusion_params is None or fusion_params.fusion_op == FusionOp.NONE:
        return backend.reduce_scatter(tensor, group)

    if fusion_params.fusion_op == FusionOp.RS_RESIDUAL_RMS_NORM:
        return reducescatter_residual_rmsnorm(
            input_tensor=tensor,
            weight=fusion_params.norm_weight,
            residual=fusion_params.residual,
            eps=fusion_params.eps,
            rank=rank,
            group=_get_process_group(group),
            add_in=fusion_params.add_in,
            fp32_acc=fusion_params.fp32_acc,
            block_quant_fp8=fusion_params.block_quant_fp8,
            # Shape-derived growth; post-capture grows are refused -- arm before capture.
            max_token_num=fusion_params.max_token_num or tensor.shape[0],
        )

    raise ValueError(
        f"Unsupported fusion_op {fusion_params.fusion_op} for fused_reduce_scatter"
    )


def fused_all_gather(
    tensor: torch.Tensor,
    rank: int,
    group: Group,
    dim: int = -1,
    backend: CommBackend | None = None,
    fusion_params: FusionParams | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """All-gather with optional fused dual-RMSNorm."""
    if backend is None:
        backend = get_global_backend()

    if fusion_params is None or fusion_params.fusion_op == FusionOp.NONE:
        return backend.all_gather(tensor, group, dim)

    if fusion_params.fusion_op == FusionOp.AG_DUAL_RMS_NORM:
        return allgather_dual_rmsnorm(
            qkv=tensor,
            weight_q_a=fusion_params.norm_weight,
            eps_q=fusion_params.eps,
            weight_kv_a=fusion_params.norm_weight_2,
            eps_kv=fusion_params.eps_2,
            rank=rank,
            group=_get_process_group(group),
            total_num_tokens=fusion_params.total_num_tokens,
            # Shape-derived growth; post-capture grows are refused -- arm before capture.
            max_token_num=fusion_params.max_token_num
            or max(tensor.shape[0], fusion_params.total_num_tokens),
            fp32_acc=fusion_params.fp32_acc,
            block_quant_fp8=fusion_params.block_quant_fp8,
        )

    raise ValueError(
        f"Unsupported fusion_op {fusion_params.fusion_op} for fused_all_gather"
    )


# ---------------------------------------------------------------------------
# Token-aware ops (uneven token distribution via TritonRSAG)
# ---------------------------------------------------------------------------

# The wire alignment of a byte-preserving row gather: the low-latency
# all-gather moves 16-byte vectors, so every rank's payload must be a
# multiple of it whatever its row count.
_ROW_GATHER_ALIGN_BYTES = 16


def token_all_gather(
    tensor: torch.Tensor,
    group: Group,
    scattered_num_tokens: list[int],
    backend=None,
) -> torch.Tensor:
    """Gather token rows into an output the caller owns.

    Args:
        tensor: This rank's local token rows.
        group: Ranks participating in the gather.
        scattered_num_tokens: Number of tokens on each rank in the group,
            e.g. [50, 50, 51, 49] for 4 ranks with 200 total tokens.
        backend: Communication backend, or None for the global backend.

    Returns:
        Rows in rank order, valid across subsequent collectives.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.token_all_gather(tensor, group, scattered_num_tokens)


def token_add3_all_gather(
    tensor: torch.Tensor,
    group: Group,
    scattered_num_tokens: list[int],
    addends: tuple[torch.Tensor, torch.Tensor] | None,
    backend=None,
) -> torch.Tensor:
    """Gather activation rows into an output the caller owns.

    Unlike :func:`token_all_gather`, a zero may arrive with either sign, which
    lets prepared one-shot states serve the gather.

    Args:
        tensor: This rank's local token rows.
        group: Ranks participating in the gather.
        scattered_num_tokens: Number of tokens on each rank in the group.
        addends: Two local contributions to add before gathering, or None.
            Pass the same choice on every rank, including ranks with zero rows.
        backend: Communication backend, or None for the global backend.

    Returns:
        Rows in rank order, valid across subsequent collectives.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.token_add3_all_gather(tensor, group, scattered_num_tokens, addends)


def token_all_gather_rows(
    rows: torch.Tensor,
    group: Group,
    scattered_num_tokens: list[int],
    backend=None,
) -> torch.Tensor:
    """Token-aware all-gather of 2-D rows of any dtype, byte-preserving.

    :func:`token_all_gather` moves bf16 rows (its low-latency solution
    asserts the dtype); pure data movement -- gathered cache rows, packed
    index-K bytes, fp32 scales, token ids -- has no dtype of its own, so
    non-bf16 rows travel as bf16 pairs of their bytes and come back viewed
    as the input dtype. The row byte width must be even. A row is padded
    to a multiple of ``_ROW_GATHER_ALIGN_BYTES`` on the wire: the
    low-latency solution moves 16-byte vectors and the row counts are the
    caller's (a query shard, a page owner's rows), so a narrow row -- one
    int64 token id is 8 bytes -- would only align for even counts.

    Args:
        rows: ``[local_rows, width]`` this rank's rows.
        group: The gather group.
        scattered_num_tokens: Rows every rank of the group contributes.

    Returns:
        ``[sum(scattered_num_tokens), width]`` rows in rank order, ``rows``'
        dtype.
    """
    if rows.dim() != 2:
        raise ValueError(f"token_all_gather_rows takes 2-D rows, got {rows.dim()}-D")
    row_bytes = rows.shape[1] * rows.element_size()
    pad_bytes = -row_bytes % _ROW_GATHER_ALIGN_BYTES
    if rows.dtype == torch.bfloat16 and pad_bytes == 0:
        return token_all_gather(rows.contiguous(), group, scattered_num_tokens, backend)
    if row_bytes % 2:
        raise ValueError(
            f"rows of {row_bytes} bytes cannot travel as bf16 pairs; pad the row "
            "to an even byte width"
        )
    payload = rows.contiguous().view(torch.uint8).view(torch.bfloat16)
    if pad_bytes:
        payload = torch.nn.functional.pad(payload, (0, pad_bytes // 2))
    gathered = token_all_gather(payload, group, scattered_num_tokens, backend)
    if pad_bytes:
        gathered = gathered[:, : row_bytes // 2].contiguous()
    return gathered.view(torch.uint8).view(rows.dtype)


def acquire_token_reduce_scatter_input(
    like: torch.Tensor, group: Group, backend: CommBackend | None = None
) -> torch.Tensor | None:
    """Borrow the input buffer for the next token reduce-scatter.

    Args:
        like: Full projection output shape, dtype and device.
        group: Ranks participating in the reduction.
        backend: Communication backend, or None for the global backend.

    Returns:
        A writable tensor matching ``like``, or None for an ordinary projection.
        Consume it before another collective reuses the same group and width.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.acquire_token_reduce_scatter_input(like, group)


def token_reduce_scatter(
    tensor: torch.Tensor,
    group: Group,
    scattered_num_tokens: list[int],
    backend=None,
) -> torch.Tensor:
    """Reduce-scatter with token-aware distribution (TritonRSAG).

    Args:
        scattered_num_tokens: Number of tokens on each rank in the group,
            e.g. [50, 50, 51, 49] for 4 ranks with 200 total tokens.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.token_reduce_scatter(tensor, group, scattered_num_tokens)


def pp_send(
    tensor: torch.Tensor,
    dst_group_index: int,
    group: Group,
    backend: CommBackend | None = None,
) -> None:
    """Send a tensor to another pipeline stage (P2P over the PP group).

    Args:
        tensor: Contiguous device tensor to send.
        dst_group_index: Destination position within ``group`` (the PP rank of
            the receiving stage), not a global rank.
        group: The PP group (one rank per stage, same intra-stage position).
        backend: Communication backend; defaults to the global backend.
    """
    if backend is None:
        backend = get_global_backend()
    backend.send(tensor.contiguous(), dst_group_index, group)


def pp_recv(
    size: torch.Size | tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    src_group_index: int,
    group: Group,
    backend: CommBackend | None = None,
) -> torch.Tensor:
    """Receive a tensor from another pipeline stage (P2P over the PP group).

    The shape/dtype are supplied by the caller: every PP rank runs the same
    deterministic scheduler, so the receiver derives the payload geometry from
    its own forward op without a metadata exchange.

    Args:
        size: Shape of the incoming tensor.
        dtype: Element type of the incoming tensor.
        device: Device to allocate the receive buffer on.
        src_group_index: Source position within ``group`` (the PP rank of the
            sending stage), not a global rank.
        group: The PP group (one rank per stage, same intra-stage position).
        backend: Communication backend; defaults to the global backend.

    Returns:
        The received tensor.
    """
    if backend is None:
        backend = get_global_backend()
    return backend.recv(torch.Size(size), dtype, device, src_group_index, group)
