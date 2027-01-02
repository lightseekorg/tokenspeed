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

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention._signature import attention_format_signature
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.kda import KdaOutputNorm

AttentionResult = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]


LSE_LN = math.log2(math.e)


# ===-----------------------------------------------------------------------===#
# GDN Kernels
# ===-----------------------------------------------------------------------===#


class GdnCheckpointLayout(str, Enum):
    """Backend-native checkpoint layout returned by GDN chunk prefill."""

    NONE = "none"
    FLA = "fla"
    FLASHINFER = "flashinfer"


@dataclass(frozen=True)
class GdnChunkPrefillResult:
    """Structured result for GDN chunk prefill.

    Args:
        out: GDN output tensor.
        final_state: Final recurrent state, when requested.
        h: Optional backend-native intermediate recurrent checkpoints.
        h_cu_starts: Optional cumulative checkpoint starts for FlashInfer layout.
        h_layout: Layout of ``h``.
    """

    out: torch.Tensor
    final_state: torch.Tensor | None
    h: torch.Tensor | None = None
    h_cu_starts: torch.Tensor | None = None
    h_layout: GdnCheckpointLayout = GdnCheckpointLayout.NONE


@dataclass(frozen=True)
class GdnPrefillStatePages:
    """Recurrent-state pages read and written by a GDN prefill scan.

    The index tensors are contiguous int32 or int64 vectors on the pool
    device with one entry per sequence.
    Repeated adjacent offsets denote an empty slot. With read and write
    indices of ``-1``, the slot has no scan work and touches no state.

    Args:
        pool: K-last state pool ``[num_pages, num_v_heads, head_v_dim, head_dim]``.
        read_indices: Device block ids in sequence order. ``-1`` starts from zero.
        write_indices: Device block ids in sequence order. ``-1`` skips the write.
            A page written by one sequence must not be read or written by another.
    """

    pool: torch.Tensor
    read_indices: torch.Tensor
    write_indices: torch.Tensor


@dataclass(frozen=True)
class GdnStateCheckpoints:
    """Recurrent states a chunk prefill stores from inside its scan.

    Sequence ``i`` stores the state after each whole multiple of
    ``every_n_tokens`` of its own tokens (counted from its ``cu_seqlens``
    start): ``len_i // every_n_tokens`` states, the ``j``-th (0-based) the
    state after ``(j + 1) * every_n_tokens`` tokens, at row
    ``cu_starts[i] + j`` of ``states``.

    Args:
        every_n_tokens: Interval in tokens; a positive multiple of
            ``GDN_STATE_CHECKPOINT_GRANULARITY``, the scan's chunk size.
        states: Caller-allocated K-last buffer ``[total, num_v_heads,
            head_v_dim, head_dim]`` with ``total = sum(len_i // every_n_tokens)``.
            Uses float32 for dense state and the pool dtype for indexed state.
        cu_starts: ``[num_seqs + 1]`` int32 cumulative per-sequence counts on
            the device of ``states``.
    """

    every_n_tokens: int
    states: torch.Tensor
    cu_starts: torch.Tensor


# Chunk-prefill kernels whose launch geometry depends only on the sequence count
# and which read the sequence bounds on device.
_DEVICE_BOUNDS_CHUNK_PREFILL = frozenset({"flashinfer_gdn_chunk_prefill"})


def _validate_gdp_params(num_householder: int, decay_lower_bound: float | None) -> None:
    if (
        isinstance(num_householder, bool)
        or not isinstance(num_householder, int)
        or num_householder < 1
    ):
        raise ValueError(
            f"num_householder must be a positive int, got {num_householder!r}"
        )
    # A log-decay floor: chunked prefill clamps causal log-gate differences to
    # at most 0, so a positive floor would make decode and prefill disagree.
    if decay_lower_bound is not None:
        if (
            isinstance(decay_lower_bound, bool)
            or not isinstance(decay_lower_bound, (int, float))
            or not math.isfinite(decay_lower_bound)
            or decay_lower_bound > 0
        ):
            raise ValueError(
                "decay_lower_bound must be a finite nonpositive float or None, "
                f"got {decay_lower_bound!r}"
            )


def _validate_householder_shapes(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    num_householder: int,
) -> tuple[int, int, int, int]:
    """Validate q/k/v/beta shapes for ``num_householder`` updates per token.

    For ``num_householder == 1``, ``k``, ``v``, and ``beta`` accept either the
    classic layout (``[..., H, K]``, ``[..., HV, V]``, ``[..., HV]``) or the
    explicit Householder axis of size 1 (``[..., H, 1, K]``, ``[..., HV, 1, V]``,
    ``[..., HV, 1]``). For ``num_householder > 1``, the explicit head-major
    Householder axis is required.

    Returns:
        ``(num_q_heads, num_v_heads, head_dim, value_head_dim)``.
    """
    if q.ndim not in (3, 4):
        raise ValueError(f"q must be 3D or 4D, got shape {tuple(q.shape)}")
    prefix = q.shape[:-2]
    num_q_heads, head_dim = q.shape[-2], q.shape[-1]
    if num_householder == 1 and k.ndim == q.ndim:
        if k.shape != q.shape:
            raise ValueError(
                f"k shape {tuple(k.shape)} must match q shape {tuple(q.shape)}"
            )
    elif k.ndim == q.ndim + 1:
        expected_k = (*prefix, num_q_heads, num_householder, head_dim)
        if k.shape != expected_k:
            raise ValueError(f"k shape {tuple(k.shape)} must be {expected_k}")
    else:
        raise ValueError(
            f"k shape {tuple(k.shape)} is incompatible with q {tuple(q.shape)} "
            f"and num_householder={num_householder}"
        )

    if num_householder == 1 and v.ndim == q.ndim:
        if v.shape[:-2] != prefix:
            raise ValueError(
                f"v leading shape {tuple(v.shape[:-2])} must match q {prefix}"
            )
        num_v_heads, value_head_dim = v.shape[-2], v.shape[-1]
    elif v.ndim == q.ndim + 1:
        if v.shape[:-3] != prefix or v.shape[-2] != num_householder:
            raise ValueError(
                f"v shape {tuple(v.shape)} must be "
                f"{(*prefix, 'HV', num_householder, 'V')}"
            )
        num_v_heads, value_head_dim = v.shape[-3], v.shape[-1]
    else:
        raise ValueError(
            f"v shape {tuple(v.shape)} is incompatible with q {tuple(q.shape)} "
            f"and num_householder={num_householder}"
        )

    if num_householder == 1 and beta.ndim == q.ndim - 1:
        if beta.shape != (*prefix, num_v_heads):
            raise ValueError(
                f"beta/b shape {tuple(beta.shape)} must be {(*prefix, num_v_heads)}"
            )
    elif beta.ndim == q.ndim:
        expected_beta = (*prefix, num_v_heads, num_householder)
        if beta.shape != expected_beta:
            raise ValueError(
                f"beta/b shape {tuple(beta.shape)} must be {expected_beta}"
            )
    else:
        raise ValueError(
            f"beta/b shape {tuple(beta.shape)} is incompatible with "
            f"num_v_heads={num_v_heads}, num_householder={num_householder}"
        )
    return num_q_heads, num_v_heads, head_dim, value_head_dim


def _classic_householder_layout(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    num_householder: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop the explicit size-1 Householder axis of validated GDN inputs.

    ``num_householder == 1`` accepts ``[..., H, 1, K]``, ``[..., HV, 1, V]``
    and ``[..., HV, 1]``; every GDN path takes the classic layout, so they are
    viewed as ``[..., H, K]``, ``[..., HV, V]`` and ``[..., HV]``.
    """
    if num_householder != 1:
        return k, v, beta
    if k.ndim == q.ndim + 1:
        k = k.squeeze(-2)
    if v.ndim == q.ndim + 1:
        v = v.squeeze(-2)
    if beta.ndim == q.ndim:
        beta = beta.squeeze(-1)
    return k, v, beta


def _chunk_prefill_traits(
    head_dim: int,
    value_head_dim: int,
    num_q_heads: int,
    num_v_heads: int,
    output_h: bool,
    qk_l2norm: bool,
    state_checkpoints: bool,
    num_householder: int,
    decay_lower_bound: float | None,
) -> dict[str, int | bool]:
    return {
        "head_dim": head_dim,
        "value_head_dim": value_head_dim,
        "num_v_gte_num_q": num_v_heads >= num_q_heads,
        "output_h": output_h,
        "qk_l2norm": qk_l2norm,
        "state_checkpoints": state_checkpoints,
        "num_householder": num_householder,
        "decay_lower_bound": decay_lower_bound is not None,
    }


def gdn_chunk_prefill_capturable(
    dtype: torch.dtype,
    *,
    head_dim: int,
    value_head_dim: int,
    num_q_heads: int,
    num_v_heads: int,
    qk_l2norm: bool,
    state_checkpoints: bool,
    num_householder: int,
    decay_lower_bound: float | None,
) -> bool:
    """Whether a CUDA graph can capture ``gdn_chunk_prefill`` at a fixed sequence count.

    The kernel selected for this geometry must size its launch from the number
    of sequences alone and read ``cu_seqlens`` on device, so a graph replayed
    with rewritten bounds of the same sequence count stays valid. With
    ``state_checkpoints`` it must also read ``GdnStateCheckpoints.cu_starts``
    on device; the interval and buffer stay those of the capture.

    Args:
        dtype: Q/K/V dtype.
        head_dim: Query/key head dimension.
        value_head_dim: Value head dimension.
        num_q_heads: Query (and key) head count.
        num_v_heads: Value head count.
        qk_l2norm: Whether the scan L2-normalizes Q/K.
        state_checkpoints: Whether the captured scan stores state checkpoints.
        num_householder: Number of Householder updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.

    Returns:
        ``True`` when the selected kernel can be captured that way.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    probe = torch.empty(0, dtype=dtype, device="meta")
    try:
        kernel = select_kernel(
            "attention",
            "gdn_chunk_prefill",
            attention_format_signature(q=probe, k=probe, v=probe),
            traits=_chunk_prefill_traits(
                head_dim,
                value_head_dim,
                num_q_heads,
                num_v_heads,
                False,
                qk_l2norm,
                state_checkpoints,
                num_householder,
                decay_lower_bound,
            ),
        )
    except NoKernelFoundError:
        return False
    return kernel.name in _DEVICE_BOUNDS_CHUNK_PREFILL


# State checkpoints land on scan chunk boundaries: every interval is a
# multiple of this many tokens.
GDN_STATE_CHECKPOINT_GRANULARITY = 64


def gdn_chunk_prefill_stores_state_checkpoints(
    dtype: torch.dtype,
    *,
    head_dim: int,
    value_head_dim: int,
    num_q_heads: int,
    num_v_heads: int,
    qk_l2norm: bool,
    interval_granularity: int,
    num_householder: int,
    decay_lower_bound: float | None,
) -> bool:
    """Whether a ``gdn_chunk_prefill`` kernel stores checkpoints at these intervals.

    That is, whether the kernel for this geometry takes ``state_checkpoints``
    (stores states from inside its scan) at intervals that are multiples of
    ``interval_granularity``.

    Args:
        dtype: Q/K/V dtype.
        head_dim: Query/key head dimension.
        value_head_dim: Value head dimension.
        num_q_heads: Query (and key) head count.
        num_v_heads: Value head count.
        qk_l2norm: Whether the scan L2-normalizes Q/K.
        interval_granularity: Every interval the caller asks for is a multiple
            of it; the scan stores only where ``interval_granularity *
            num_householder`` is a multiple of
            ``GDN_STATE_CHECKPOINT_GRANULARITY``.
        num_householder: Number of Householder updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.

    Returns:
        ``True`` when kernel selection finds one and the intervals fit it.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    if (
        interval_granularity <= 0
        or (interval_granularity * num_householder) % GDN_STATE_CHECKPOINT_GRANULARITY
    ):
        return False
    probe = torch.empty(0, dtype=dtype, device="meta")
    try:
        select_kernel(
            "attention",
            "gdn_chunk_prefill",
            attention_format_signature(q=probe, k=probe, v=probe),
            traits=_chunk_prefill_traits(
                head_dim,
                value_head_dim,
                num_q_heads,
                num_v_heads,
                False,
                qk_l2norm,
                True,
                num_householder,
                decay_lower_bound,
            ),
        )
    except NoKernelFoundError:
        return False
    return True


def gdn_chunk_prefill_supports_state_pages(
    dtype: torch.dtype,
    *,
    state_dtype: torch.dtype,
    head_dim: int,
    value_head_dim: int,
    num_q_heads: int,
    num_v_heads: int,
    qk_l2norm: bool,
    state_checkpoints: bool,
    num_householder: int,
    decay_lower_bound: float | None,
) -> bool:
    """Check whether the selected scan can read and write the state pool.

    Args:
        dtype: Q/K/V dtype.
        state_dtype: Recurrent-state pool dtype.
        head_dim: Query and key head dimension.
        value_head_dim: Value head dimension.
        num_q_heads: Query and key head count.
        num_v_heads: Value head count.
        qk_l2norm: Whether to L2-normalize Q/K in the scan.
        state_checkpoints: Whether the scan stores in-forward checkpoints.
        num_householder: Number of Householder updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.

    Returns:
        True when indexing the state pool preserves kernel selection.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    probe = torch.empty(0, dtype=dtype, device="meta")
    signature = attention_format_signature(q=probe, k=probe, v=probe)
    traits = _chunk_prefill_traits(
        head_dim,
        value_head_dim,
        num_q_heads,
        num_v_heads,
        False,
        qk_l2norm,
        state_checkpoints,
        num_householder,
        decay_lower_bound,
    )
    try:
        dense = select_kernel(
            "attention", "gdn_chunk_prefill", signature, traits=traits
        )
        indexed = select_kernel(
            "attention",
            "gdn_chunk_prefill",
            signature,
            features=frozenset({"state_pages"}),
            traits={**traits, "state_dtype": state_dtype},
        )
    except NoKernelFoundError:
        return False
    return dense.name == indexed.name


def warmup_gdn_prefill_checkpoints(
    dtype: torch.dtype,
    *,
    device: str | torch.device,
    max_tokens: int,
    head_dim: int,
    value_head_dim: int,
    num_q_heads: int,
    num_v_heads: int,
    qk_l2norm: bool,
    num_householder: int,
    decay_lower_bound: float | None,
) -> None:
    """Warm the selected scan's dense FP32 checkpoint variants on scratch.

    Pass the target device, Q/K/V dtype and per-rank scan geometry from
    ``gdn_chunk_prefill_capturable``. ``max_tokens`` bounds an eager extend,
    which can exceed the largest captured graph. No cache state is used.
    """
    probe = torch.empty(0, dtype=dtype, device="meta")
    kernel = select_kernel(
        "attention",
        "gdn_chunk_prefill",
        attention_format_signature(q=probe, k=probe, v=probe),
        traits=_chunk_prefill_traits(
            head_dim,
            value_head_dim,
            num_q_heads,
            num_v_heads,
            False,
            qk_l2norm,
            True,
            num_householder,
            decay_lower_bound,
        ),
    )
    if kernel.name == "flashinfer_gdn_chunk_prefill":
        from tokenspeed_kernel.ops.attention.gdn import flashinfer

        flashinfer.warmup_prefill_checkpoints(
            device, num_q_heads, num_v_heads, max_tokens=max_tokens
        )


def gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None,
    initial_state: torch.Tensor | GdnPrefillStatePages,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    decay_lower_bound: float | None,
    qk_l2norm: bool = False,
    output_final_state: bool = True,
    output_h: bool = False,
    state_checkpoints: GdnStateCheckpoints | None = None,
    override: str | None = None,
    solution: str | None = None,
) -> GdnChunkPrefillResult:
    """Run Gated Delta Net / Gated DeltaProduct chunked prefill through kernel selection.

    Args:
        q: Query tensor shaped ``[1, total_tokens, num_q_heads, head_dim]``.
        k: Key tensor shaped ``[1, total_tokens, num_k_heads, head_dim]`` for
            ``num_householder == 1``, or head-major
            ``[1, total_tokens, num_k_heads, num_householder, head_dim]``.
        v: Value tensor shaped ``[1, total_tokens, num_v_heads, head_v_dim]``
            for ``num_householder == 1``, or head-major
            ``[1, total_tokens, num_v_heads, num_householder, head_v_dim]``.
        g: Log-space forget gate shaped ``[1, total_tokens, num_v_heads]``.
        beta: Beta gate shaped ``[1, total_tokens, num_v_heads]`` for
            ``num_householder == 1``, or head-major
            ``[1, total_tokens, num_v_heads, num_householder]``.
        scale: Attention scale. ``None`` lets the implementation use its default.
        initial_state: Dense recurrent state, K-last ``[batch, num_v_heads,
            head_v_dim, head_dim]``, or a pool and its per-sequence read and
            write indices. Indexed state requires ``output_final_state=True``.
        cu_seqlens: Cumulative sequence lengths (in real tokens) for
            variable-length prefill. The Triton scan caches chunk plans by
            this tensor's identity: call ``clear_chunk_plan_cache()`` before
            reusing a tensor rewritten in place.
        num_householder: Number of Householder delta updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.
        qk_l2norm: Whether the selected kernel should L2-normalize Q/K.
        output_final_state: Whether to return the final recurrent state.
        output_h: Whether to return intermediate recurrent checkpoints in the
            selected backend's native layout.
        state_checkpoints: Optional caller-owned buffer the scan stores
            states into at a fixed interval (see ``GdnStateCheckpoints``);
            exclusive with ``output_h``.
        override: Optional kernel override name.
        solution: Optional kernel solution to force through normal selection.

    Returns:
        ``GdnChunkPrefillResult`` with output, final state (the updated pool
        for indexed state), and optional backend-native recurrent checkpoints.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    num_q_heads, num_v_heads, head_dim, value_head_dim = _validate_householder_shapes(
        q, k, v, beta, num_householder
    )
    k, v, beta = _classic_householder_layout(q, k, v, beta, num_householder)
    if output_h and state_checkpoints is not None:
        raise ValueError(
            "gdn_chunk_prefill: output_h and state_checkpoints are exclusive"
        )
    traits = _chunk_prefill_traits(
        head_dim,
        value_head_dim,
        num_q_heads,
        num_v_heads,
        output_h,
        qk_l2norm,
        state_checkpoints is not None,
        num_householder,
        decay_lower_bound,
    )
    features = None
    if isinstance(initial_state, GdnPrefillStatePages):
        if not output_final_state or output_h:
            raise ValueError(
                "indexed GDN prefill requires final state and does not return h"
            )
        features = frozenset({"state_pages"})
        traits = {**traits, "state_dtype": initial_state.pool.dtype}
    signature = attention_format_signature(q=q, k=k, v=v)
    kernel = select_kernel(
        "attention",
        "gdn_chunk_prefill",
        signature,
        features=features,
        traits=traits,
        solution=solution,
        override=override,
    )

    shape_params = {
        "batch_size": cu_seqlens.shape[0] - 1,
        "total_tokens": q.shape[1] if q.dim() == 4 else q.shape[0],
        "num_q_heads": num_q_heads,
        "num_v_heads": num_v_heads,
        "head_dim": head_dim,
        "head_v_dim": value_head_dim,
        "num_householder": num_householder,
    }
    ShapeCapture.get().record(
        "attention",
        "gdn_chunk_prefill",
        kernel.name,
        q.dtype,
        shape_params,
    )

    with kernel_scope(
        "attention",
        "gdn_chunk_prefill",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            num_householder=num_householder,
            decay_lower_bound=decay_lower_bound,
            qk_l2norm=qk_l2norm,
            output_final_state=output_final_state,
            output_h=output_h,
            state_checkpoints=state_checkpoints,
        )


def _qkv_rows_strided(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Whether q/k/v rows lie farther apart than one packed q|k|v row.

    Contiguous tensors, and the sections of one dense ``[..., q | k | v]``
    row split apart (as the dense decode path hands them over), are not
    strided; views into a wider projection row are. Handles both 4D
    ``[B, T, H, D]`` and 5D ``[B, T, H, n, D]`` Householder layouts.
    """
    width = sum(math.prod(t.shape[2:]) for t in (q, k, v))
    for t in (q, k, v):
        if t.is_contiguous():
            continue
        expected = 1
        for dim in reversed(range(2, t.ndim)):
            if t.shape[dim] != 1 and t.stride(dim) != expected:
                return True
            expected *= t.shape[dim]
        row = width
        for dim in (1, 0):
            if t.shape[dim] != 1 and t.stride(dim) != row:
                return True
            row *= t.shape[dim]
    return False


def _requires_padding_safe_decode(
    state_dtype: torch.dtype, *, output_only: bool, solution: str | None
) -> bool:
    # Automatic BF16 writes must preserve the reserved null page. Explicit
    # solutions retain their documented padding contract; overrides still win.
    return state_dtype == torch.bfloat16 and not output_only and solution is None


def gdn_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    num_householder: int,
    decay_lower_bound: float | None,
    scale: float | None = None,
    output_state_indices: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
    override: str | None = None,
    solution: str | None = None,
) -> torch.Tensor:
    """Run one single-token (T=1) GDN / GDP decode step through kernel selection.

    Args:
        q: Query tensor shaped ``[B, 1, num_q_heads, head_dim]``.
        k: Key tensor shaped ``[B, 1, num_q_heads, head_dim]`` for
            ``num_householder == 1``, or head-major
            ``[B, 1, num_q_heads, num_householder, head_dim]``.
        v: Value tensor shaped ``[B, 1, num_v_heads, head_v_dim]`` for
            ``num_householder == 1``, or head-major
            ``[B, 1, num_v_heads, num_householder, head_v_dim]``.
            q/k/v may be sections of one packed ``q | k | v`` row. Rows
            spaced wider (views into a projection row; heads stay
            contiguous) only reach kernels declaring the ``strided_qkv``
            trait (see ``gdn_decode_supports``).
        A_log: Floating-point log decay parameter shaped ``[num_v_heads]``.
            Backends that require FP32 normalize it internally.
        a: Input-dependent decay shaped ``[B, 1, num_v_heads]``.
        dt_bias: Floating-point decay bias shaped ``[num_v_heads]``. Backends
            that require FP32 normalize it internally.
        b: Update-gate (beta) input shaped ``[B, 1, num_v_heads]`` for
            ``num_householder == 1``, or head-major
            ``[B, 1, num_v_heads, num_householder]``.
        initial_state: SSM state pool, K-last ``[pool_size, num_v_heads,
            head_v_dim, head_dim]`` (matches the runtime's SSM state pool).
        initial_state_indices: Per-batch read row, shaped ``[B]``. ``-1``
            marks CUDA-graph padding; handled internally, no caller clamp
            needed.
        num_householder: Number of Householder delta updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.
        scale: Attention scale. ``None`` lets the implementation use its default.
        output_state_indices: Per-batch write row, shaped ``[B]``. ``None``
            writes back to ``initial_state_indices`` (the common, non-flat
            pool case); pass distinct rows for flat dual-index state paging.
        use_qk_l2norm: Whether the selected kernel should L2-normalize Q/K.
        override: Optional kernel override name.
        solution: Optional kernel solution to force through normal selection.

    Returns:
        Decode output shaped ``[B, 1, num_v_heads, head_v_dim]`` (q.dtype).
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    _, num_v_heads, head_dim, value_head_dim = _validate_householder_shapes(
        q, k, v, b, num_householder
    )
    k, v, b = _classic_householder_layout(q, k, v, b, num_householder)
    signature = attention_format_signature(q=q, k=k, v=v)
    traits = {
        "head_dim": head_dim,
        "value_head_dim": value_head_dim,
        "num_householder": num_householder,
        "decay_lower_bound": decay_lower_bound is not None,
        "padding_safe": _requires_padding_safe_decode(
            initial_state.dtype, output_only=False, solution=solution
        ),
        "strided_state": not initial_state.is_contiguous(),
    }
    if solution != "flashinfer":
        # Only the legacy FlashInfer solution retains its old padding contract.
        # Other named solutions must still accept the actual state dtype.
        traits["state_dtype"] = initial_state.dtype
    if _qkv_rows_strided(q, k, v):
        traits["strided_qkv"] = True
    kernel = select_kernel(
        "attention",
        "gdn_decode_step",
        signature,
        traits=traits,
        solution=solution,
        override=override,
    )
    with kernel_scope(
        "attention",
        "gdn_decode_step",
        q.dtype,
        kernel_name=kernel.name,
        batch_size=q.shape[0],
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        head_v_dim=value_head_dim,
    ):
        return kernel(
            q=q,
            k=k,
            v=v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            num_householder=num_householder,
            decay_lower_bound=decay_lower_bound,
            scale=scale,
            output_state_indices=output_state_indices,
            use_qk_l2norm=use_qk_l2norm,
        )


# ReplaySSM draft trees of these sizes verify in the chunked form, which keeps no node states:
# from GDN_TREE_VERIFY_CHUNKED_MIN_NODES nodes (GDN_TREE_VERIFY_CHUNKED_MIN_NODES_BF16 with
# bf16 q and state) to GDN_TREE_VERIFY_CHUNKED_MAX_NODES. On gfx950 the chunked verify costs
# about the same for any tree in its 16-row tile while the step-by-step one writes every node's
# state, so it takes trees from 6 nodes, and from 3 with bf16 q and state (raw-MMA products).
# The maximum is measured up to 16 nodes on Blackwell and up to 32 on gfx950, where the 17- to
# 32-node chunked verify (one 32-row tile) is 3.6x faster than the step-by-step one.
GDN_TREE_VERIFY_CHUNKED_MIN_NODES = 6 if current_platform().is_cdna4 else 8
GDN_TREE_VERIFY_CHUNKED_MIN_NODES_BF16 = (
    3 if current_platform().is_cdna4 else GDN_TREE_VERIFY_CHUNKED_MIN_NODES
)
GDN_TREE_VERIFY_CHUNKED_MAX_NODES = 32 if current_platform().is_cdna4 else 16


def gdn_tree_verify_chunked_min_nodes(
    state_dtype: torch.dtype, q_dtype: torch.dtype
) -> int:
    """The fewest nodes of a ReplaySSM draft tree with ``q_dtype`` q/k over a
    ``state_dtype`` state that ``gdn_decode_mtp`` verifies in the chunked form.
    The bf16 minimum needs bf16 q and state: only they take the raw-MMA path."""
    if state_dtype == q_dtype == torch.bfloat16:
        return GDN_TREE_VERIFY_CHUNKED_MIN_NODES_BF16
    return GDN_TREE_VERIFY_CHUNKED_MIN_NODES


def gdn_tree_verify_needs_node_states(
    num_nodes: int, *, state_dtype: torch.dtype, q_dtype: torch.dtype
) -> bool:
    """Whether a ReplaySSM draft-tree ``gdn_decode_mtp`` of ``num_nodes`` nodes
    with ``q_dtype`` q/k over a ``state_dtype`` state takes an
    ``intermediate_states_buffer``: trees outside
    ``gdn_tree_verify_chunked_min_nodes(state_dtype, q_dtype)`` to
    ``GDN_TREE_VERIFY_CHUNKED_MAX_NODES`` nodes verify step by step and reload
    their branch points' states from it. GDN only: ``gdn_decode_mtp`` rejects a
    GDP (``num_householder > 1``) tree without ``output_state_indices``."""
    return not (
        gdn_tree_verify_chunked_min_nodes(state_dtype, q_dtype)
        <= num_nodes
        <= GDN_TREE_VERIFY_CHUNKED_MAX_NODES
    )


class GdnChainVerifyForm(str, Enum):
    """How a ReplaySSM chain verify runs (``gdn_chain_verify_form``)."""

    # Step by step through ``gdn_decode_mtp``.
    STEP = "step"
    # Chunked as a one-path tree through ``gdn_decode_mtp``.
    TREE = "tree"
    # Chunked through ``gdn_chain_verify`` (16-bit state, tensor-core products).
    CHAIN = "chain"


# A ReplaySSM chain verifies faster in the tree form from these sizes on, measured on Blackwell.
# ``gdn_chain_verify`` holds at most ``GDN_CHAIN_VERIFY_MAX_TOKENS`` rows.
GDN_CHAIN_VERIFY_MAX_TOKENS = 16
GDN_CHAIN_VERIFY_CHUNKED_MIN_TOKENS = 13
GDN_CHAIN_VERIFY_CHUNKED_MIN_STATES = 24

# State dtypes whose 2- to 16-token chains take the chain form (measured on Blackwell).
GDN_CHAIN_VERIFY_CHAIN_STATE_DTYPES = frozenset({torch.bfloat16})


def gdn_chain_verify_supported(
    head_k_dim: int, head_v_dim: int, state_dtype: torch.dtype
) -> bool:
    """Whether ``gdn_chain_verify`` takes 16-bit state and equal power-of-two dims from 64."""
    return (
        state_dtype in (torch.bfloat16, torch.float16)
        and head_k_dim == head_v_dim
        and head_k_dim >= 64
        and head_k_dim & (head_k_dim - 1) == 0
    )


def gdn_chain_verify_form(
    num_tokens: int, num_states: int, state_dtype: torch.dtype, *, chain_form: bool
) -> GdnChainVerifyForm:
    """The fastest form of a chain of ``num_tokens`` over ``num_states`` states."""
    if not current_platform().is_blackwell or num_tokens > GDN_CHAIN_VERIFY_MAX_TOKENS:
        return GdnChainVerifyForm.STEP
    if (
        chain_form
        and num_tokens >= 2
        and state_dtype in GDN_CHAIN_VERIFY_CHAIN_STATE_DTYPES
    ):
        return GdnChainVerifyForm.CHAIN
    if (
        num_tokens >= GDN_CHAIN_VERIFY_CHUNKED_MIN_TOKENS
        and num_states >= GDN_CHAIN_VERIFY_CHUNKED_MIN_STATES
    ):
        return GdnChainVerifyForm.TREE
    return GdnChainVerifyForm.STEP


def _chunked_chain_supported(
    num_tokens: int, head_dim: int, value_head_dim: int, state_dtype: torch.dtype
) -> bool:
    return gdn_chain_verify_supported(head_dim, value_head_dim, state_dtype) and (
        gdn_chain_verify_form(num_tokens, 0, state_dtype, chain_form=True)
        is GdnChainVerifyForm.CHAIN
    )


def _chain_rows_dense(*tensors: torch.Tensor) -> bool:
    """Dense heads and request-major rows, including packed-projection views."""
    return all(
        t.stride(-1) == 1
        and (t.ndim != 4 or t.stride(2) == t.shape[3])
        and (t.shape[0] <= 1 or t.stride(0) == t.shape[1] * t.stride(1))
        for t in tensors
    )


@dataclass(frozen=True)
class GdnPendingReplay:
    """Previous accepted prefixes consumed by the next layer's WY verify.

    ``payload`` holds two contiguous batch banks, ``[2,L,B*T,width]``.
    ``layer`` selects this layer; ``rows`` maps current requests to flattened
    bank/row ids (-1 for committed state). ``steps`` and ``pages`` retain the
    accepted lengths and live pages of those rows, independently of refresh.
    A snapshot can supply ``steps`` as a contiguous ``[1,B]`` view of the
    current batch's accepted lengths. Its ``rows`` already match the live pages
    across all layers. Unmatched requests carry a negative row and zero length.
    ``write_bank`` is a device scalar selecting the current payload destination.
    Only BF16, K=V=128, four-token chains with in-place state are supported.
    """

    payload: torch.Tensor
    layer: int
    rows: torch.Tensor
    steps: torch.Tensor
    pages: torch.Tensor
    write_bank: torch.Tensor


@dataclass(frozen=True)
class GdnConvolutionPendingReplay(GdnPendingReplay):
    """Pending replay whose current Q/K/V come from banked convolution.

    The checkpoint, accepted payload and snapshot metadata are readable
    before convolution. WY waits for convolution to complete before reading
    current Q/K/V.
    """


@dataclass(frozen=True)
class GdnRetainedReplay:
    """One layer's bounded accepted history and candidate record destination.

    Records are FP32 ``[slots, capacity, H*K + HV*(V+1)]``, packed as
    normalized keys, corrections, then log decays. Slots map this batch's
    rows to the record arena. Previous rows index flattened metadata banks
    in previous_lengths, or are -1 when verify starts from the dense page.
    The caller makes room for the entire candidate window before verify.
    """

    records: torch.Tensor
    slots: torch.Tensor
    previous_rows: torch.Tensor
    previous_lengths: torch.Tensor


@dataclass(frozen=True)
class GdnFlashInferReplay:
    """FP16 base, private slot history, prepared cursors and caller-owned verify output.

    Attributes:
        state: FP16 recurrent bases [rows, HV, V, K] for one layer.
            Rows are physical pages when state_pages or packed_page_bits
            is set, otherwise execution slots. Verify folds history in place.
        keys: BF16 ring of normalized keys ``[slots, H, 32, K]``.
        updates: FP16 ring of corrections ``[slots, HV, 32, V]``.
        gates: FP32 ring of cumulative log decays ``[slots, HV, 32]``.
        slots: INT32 ``[B]`` execution slots, optionally packed with page IDs.
            A negative value skips the row.
        lengths: INT32 ``[B]`` accepted history entries of each row's slot.
        bases: INT32 ``[B]`` ring index of each row's first history entry.
        output: Contiguous BF16 ``[B, T, HV, V]`` buffer that verify writes
            and returns. The caller owns it until its last consumer and
            clears the rows that verify skips.
        flush_min: History length from which verify folds a row's history
            into ``state`` before appending its candidates.
        state_pages: Separate INT32 [B] physical page IDs for unpacked rows.
        packed_page_bits: Number of low bits of slots holding the state page
            when execution slots and physical pages share one int32.
    """

    state: torch.Tensor
    keys: torch.Tensor
    updates: torch.Tensor
    gates: torch.Tensor
    slots: torch.Tensor
    lengths: torch.Tensor
    bases: torch.Tensor
    output: torch.Tensor
    flush_min: int
    state_pages: torch.Tensor | None = None
    packed_page_bits: int | None = None


def _validate_retained_replay(replay, q, k, v, a, b, state, indices) -> None:
    batch, tokens, heads, key_dim = q.shape
    value_heads, value_dim = v.shape[2:]
    if (
        not heads
        or not value_heads
        or value_heads % heads
        or k.shape != q.shape
        or v.shape[:2] != (batch, tokens)
        or a.shape != (batch, tokens, value_heads)
        or b.shape != a.shape
        or state.shape[1:] != (value_heads, value_dim, key_dim)
        or state.stride()[1:] != (value_dim * key_dim, key_dim, 1)
        or indices.shape != (batch,)
        or replay.records.ndim != 3
        or replay.records.shape[1] < tokens
        or replay.records.shape[2] != heads * key_dim + value_heads * (value_dim + 1)
        or replay.slots.shape != (batch,)
        or replay.previous_rows.shape != (batch,)
        or replay.previous_lengths.ndim != 2
        or replay.previous_lengths.shape[0] != 2
        or replay.previous_lengths.shape[1] < batch
    ):
        raise ValueError(
            "retained GDN verify requires compatible state and record geometry"
        )
    for tensor, dtype in (
        (replay.records, torch.float32),
        (replay.slots, torch.int64),
        (replay.previous_rows, torch.int32),
        (replay.previous_lengths, torch.int32),
    ):
        if (
            tensor.dtype != dtype
            or tensor.device != q.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "retained GDN records and metadata must be contiguous on the query device"
            )


def gdn_retained_replay_supported(
    dtype: torch.dtype,
    *,
    state_dtype: torch.dtype,
    verify_width: int,
    num_householder: int,
    decay_lower_bound: float | None,
) -> bool:
    """Check retained-replay kernel support for a chain verify window.

    Args:
        dtype: Data type of the query, key, and value tensors.
        state_dtype: Data type of the recurrent state pool.
        verify_width: Number of tokens per chain verify window.
        num_householder: Number of Householder updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.

    Returns:
        True if a registered retained-replay verify kernel matches.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    if num_householder != 1 or decay_lower_bound is not None:
        return False
    probe = torch.empty(0, dtype=dtype, device="meta")
    try:
        select_kernel(
            "attention",
            "gdn_decode_mtp_retained",
            attention_format_signature(q=probe, k=probe, v=probe),
            traits={"state_dtype": state_dtype, "verify_tokens": verify_width},
        )
    except NoKernelFoundError:
        return False
    return True


def _validate_pending_replay(pending, q, k, v, a, b, state, indices) -> None:
    batch, tokens, heads, dim = q.shape
    vheads = v.shape[2]
    width = heads * dim + vheads * v.shape[-1] + 2 * vheads
    payload = pending.payload
    if payload.ndim != 4 or pending.steps.ndim != 2:
        raise ValueError(
            "pending replay needs banked payloads and accepted-length rows"
        )
    capacity = payload.shape[2] // 4
    layers = payload.shape[1]
    if (
        tokens != 4
        or dim != 128
        or v.shape[-1] != 128
        or heads < 1
        or vheads < heads
        or vheads % heads
        or batch > capacity
        or not 0 <= pending.layer < layers
        or payload.shape != (2, layers, capacity * 4, width)
        or pending.steps.shape not in ((2, capacity), (1, batch))
        or pending.pages.shape != (2, layers, capacity)
        or pending.rows.shape != (batch,)
        or pending.write_bank.shape != (1,)
        or k.shape != q.shape
        or v.shape[:2] != q.shape[:2]
        or a.shape != (batch, 4, vheads)
        or b.shape != a.shape
        or state.ndim != 4
        or state.shape[1:] != (vheads, 128, 128)
        or indices.shape != (batch,)
    ):
        raise ValueError(
            "pending replay requires matching batch banks and BF16 H/HV K128/V128 T4 geometry"
        )
    for tensor in (payload, q, k, v, state):
        if tensor.dtype != torch.bfloat16 or tensor.device != q.device:
            raise ValueError(
                "pending replay activations, payload and state must be BF16 on one device"
            )
    for tensor in (pending.steps, pending.pages, pending.rows, pending.write_bank):
        if (
            tensor.dtype != torch.int32
            or tensor.device != q.device
            or not tensor.is_contiguous()
        ):
            raise ValueError("pending replay metadata must be contiguous device int32")
    if not payload.is_contiguous():
        raise ValueError("pending replay payload banks must be contiguous")
    if any(t.device != q.device for t in (a, b, indices)):
        raise ValueError(
            "pending replay gates and state indices must share the query device"
        )


def gdn_pending_replay_supported(
    dtype: torch.dtype,
    *,
    geometry: tuple[int, int, int, int],
    state_dtype: torch.dtype,
    num_householder: int,
    decay_lower_bound: float | None,
) -> bool:
    """Return registry support for activation/state dtypes and (H, HV, K, V).

    The contract is output-only four-token chain verify with in-place BF16
    state. No payloads are allocated or device data read by this query.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    heads, vheads, _, _ = geometry
    if (
        num_householder != 1
        or decay_lower_bound is not None
        or dtype != torch.bfloat16
        or state_dtype != torch.bfloat16
        or geometry[2:] != (128, 128)
        or heads < 1
        or vheads < heads
        or vheads % heads
        or vheads % 4
    ):
        return False
    signature = attention_format_signature(
        q=torch.empty((), dtype=dtype),
        k=torch.empty((), dtype=dtype),
        v=torch.empty((), dtype=dtype),
    )
    try:
        kernel = select_kernel(
            "attention",
            "gdn_decode_mtp",
            signature,
            traits={
                "head_dim": 128,
                "value_head_dim": 128,
                "verify_tokens": 4,
                "num_householder": 1,
                "decay_lower_bound": False,
                "output_only": True,
                "tree": False,
                "varlen": False,
                "pending_replay": True,
            },
        )
    except NoKernelFoundError:
        return False
    return True in KernelRegistry.get().get_by_name(kernel.name).traits.get(
        "pending_replay", ()
    )


def gdn_decode_packed(
    q,
    k,
    v,
    *,
    A_log,
    a,
    dt_bias,
    b,
    initial_state,
    initial_state_indices,
    output_state,
    output_state_indices,
    query_start_loc,
    verify_width,
    scale=None,
    use_qk_l2norm=True,
):
    """Scan packed [1, T, heads, dim] rows by device CSR bounds.

    initial_state_indices is [B]. Optional output_state_indices [B,W] stage
    each live endpoint in private scratch; None leaves committed state intact
    for ReplaySSM. Returned capacity-shaped output has zero inactive tail.
    """
    bs = query_start_loc.numel() - 1
    if (
        query_start_loc.dtype not in (torch.int32, torch.int64)
        or not query_start_loc.is_contiguous()
        or verify_width < 1
    ):
        raise ValueError(
            "packed GDN requires contiguous integer CSR and positive width"
        )
    if (
        q.ndim != 4
        or q.shape[0] != 1
        or k.shape != q.shape
        or v.ndim != 4
        or v.shape[:2] != q.shape[:2]
        or a.shape != v.shape[:3]
        or b.shape != v.shape[:3]
        or query_start_loc.ndim != 1
        or initial_state_indices.shape != (bs,)
        or (
            output_state_indices is not None
            and output_state_indices.shape != (bs, verify_width)
        )
    ):
        raise ValueError("invalid packed GDN geometry")
    for indices in (initial_state_indices, output_state_indices):
        if indices is not None and (
            indices.dtype not in (torch.int32, torch.int64)
            or not indices.is_contiguous()
        ):
            raise ValueError("packed GDN requires contiguous integer state indices")
    kernel = select_kernel(
        "attention",
        "gdn_decode_packed",
        attention_format_signature(q=q, k=k, v=v),
        traits={
            "head_dim": q.shape[-1],
            "value_head_dim": v.shape[-1],
            "verify_tokens": verify_width,
            "output_only": output_state is None and output_state_indices is None,
            "wy_compatible": (
                q.dtype == k.dtype == v.dtype
                and q.shape[2] > 0
                and v.shape[2] > 0
                and v.shape[2] % q.shape[2] == 0
                and initial_state.shape[1:] == (v.shape[2], 128, 128)
                and initial_state.stride()[1:] == (16384, 128, 1)
                and initial_state.stride(0) >= v.shape[2] * 16384
                and A_log.shape == dt_bias.shape == (v.shape[2],)
                and all(
                    t.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    for t in (a, b, A_log, dt_bias, initial_state)
                )
                and A_log.is_contiguous()
                and dt_bias.is_contiguous()
                and initial_state_indices.is_contiguous()
                and initial_state_indices.dtype in (torch.int32, torch.int64)
            ),
        },
    )
    ShapeCapture.get().record(
        "attention",
        "gdn_decode_packed",
        kernel.name,
        q.dtype,
        {
            "batch_size": bs,
            "query_capacity": q.shape[1],
            "verify_width": verify_width,
            "num_v_heads": v.shape[-2],
            "head_dim": q.shape[-1],
            "head_v_dim": v.shape[-1],
        },
    )
    return kernel(
        q=q,
        k=k,
        v=v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        output_state=output_state,
        output_state_indices=output_state_indices,
        query_start_loc=query_start_loc,
        verify_width=verify_width,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
    )


def gdn_decode_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    num_householder: int,
    decay_lower_bound: float | None,
    scale: float | None = None,
    disable_state_update: bool = True,
    use_qk_l2norm: bool = True,
    intermediate_states_buffer: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    output_state: torch.Tensor | None = None,
    tree_ancestors: torch.Tensor | None,
    pending_replay: GdnPendingReplay | GdnRetainedReplay | GdnFlashInferReplay | None,
    replay_payload: torch.Tensor | None = None,
    output_norm: KdaOutputNorm | None = None,
    override: str | None = None,
    solution: str | None = None,
) -> torch.Tensor:
    """Run one multi-token (T>1) GDN / GDP MTP verify step through kernel selection.

    Args:
        q: Query tensor shaped ``[B, T, num_q_heads, head_dim]``.
        k: Key tensor shaped ``[B, T, num_q_heads, head_dim]`` for
            ``num_householder == 1``, or head-major
            ``[B, T, num_q_heads, num_householder, head_dim]``.
        v: Value tensor shaped ``[B, T, num_v_heads, head_v_dim]`` for
            ``num_householder == 1``, or head-major
            ``[B, T, num_v_heads, num_householder, head_v_dim]``.
        A_log: Floating-point log decay parameter shaped ``[num_v_heads]``.
            Backends that require FP32 normalize it internally.
        a: Input-dependent decay shaped ``[B, T, num_v_heads]``. Its rows may
            be spaced wider (views into a projection row); every solution reads
            a and b by stride.
        dt_bias: Floating-point decay bias shaped ``[num_v_heads]``. Backends
            that require FP32 normalize it internally.
        b: Update-gate (beta) input shaped ``[B, T, num_v_heads]`` for
            ``num_householder == 1``, or head-major
            ``[B, T, num_v_heads, num_householder]``.
        initial_state: SSM state pool, K-last ``[pool_size, num_v_heads,
            head_v_dim, head_dim]`` (matches the runtime's SSM state pool).
        initial_state_indices: Per-batch read row, shaped ``[B]``. When
            ``output_state_indices`` is not provided and
            ``disable_state_update=False``, the final state is written back to
            that same row. Padding handling is solution and state-dtype
            specific: the portable Triton and FlashInfer FP32 paths suppress
            state reads and writes for negative rows, while FlashInfer's BF16
            fast path redirects them to row 0 and requires the caller to
            reserve that row.
        num_householder: Number of Householder delta updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.
        scale: Attention scale. ``None`` lets the implementation use its default.
        disable_state_update: When True (default), never write back to
            ``initial_state_indices``.
        use_qk_l2norm: Whether the selected kernel should L2-normalize Q/K.
        intermediate_states_buffer: Optional batch-scoped ``[B, T,
            num_v_heads, head_v_dim, head_dim]`` (K-last, same dtype as
            ``initial_state``) buffer that receives every step's post-update
            state at ``buffer[i_n, step]`` (for a ReplaySSM tree, only the
            branch points' states).
        output_state_indices: Optional per-token state-pool destinations shaped
            ``[B, T]`` with dtype ``torch.int32``. When provided, each
            post-update state ``h_{t+1}`` is written directly to
            ``initial_state[output_state_indices[i, t]]``. Negative entries
            are safe only when the selected solution skips the corresponding
            negative initial-state row; otherwise entries must be
            non-negative. This is mutually exclusive with
            ``intermediate_states_buffer`` and requires
            ``disable_state_update=False``.
        output_state: Optional K-last pool shaped like ``initial_state`` (any
            row count) that ``output_state_indices`` addresses instead of
            ``initial_state``, so a verify can read the committed state in
            place and stage its per-token states elsewhere. Requires
            ``output_state_indices``; only kernels declaring the
            ``separate_output_state`` trait accept it (see
            ``gdn_decode_supports``).
        tree_ancestors: Optional contiguous int64 ``[B, T]`` draft-tree
            ancestor-or-self bitmask, ``T <= 64``: bit ``s`` of row ``t`` is
            set when step ``s`` is ``t`` or one of its ancestors, and ancestors
            precede their descendants. Step ``t`` continues from its parent's
            state (the initial state for a root) instead of step ``t - 1``.
            With ``output_state_indices`` every node's state goes to the pool;
            without it (ReplaySSM verify) the pool is left untouched, which
            needs ``disable_state_update`` and ``num_householder == 1``, and an
            ``intermediate_states_buffer`` is given exactly when
            ``gdn_tree_verify_needs_node_states(T, state_dtype=initial_state.dtype,
            q_dtype=q.dtype)``.
            Kernel selection requires tree support; ``None`` is a chain.
        pending_replay: Pass None for committed-state verify. Every replay descriptor
            requires an output-only chain verify with ``replay_payload=None``.
            ``GdnPendingReplay`` replays accepted prefixes from payload banks.
            ``GdnRetainedReplay`` reads accepted FP32 history records and writes
            candidate records into the same arena. It requires ``output_norm=None``.
            ``GdnFlashInferReplay`` verifies against the FP16 base in the
            descriptor and returns its caller-owned ``output``.
            It requires ``output_norm=None``, ``use_qk_l2norm=True``, no
            ``override`` or ``solution``, and the GDN recurrence
            (``num_householder=1``, ``decay_lower_bound=None``).
        replay_payload: Optional contiguous ``[B * T, num_q_heads * n * head_dim +
            num_v_heads * n * head_v_dim + (1 + n) * num_v_heads]`` ReplaySSM
            payload, in the inputs' dtype, that a chunked ReplaySSM tree verify
            fills with each token's ``[k | v | a | b]`` as read. The CuTe DSL
            solution also fills this payload for a chain. Requires
            ``use_qk_l2norm=True``: ``gdn_replay_commit`` normalizes the raw
            keys it reads back.
        output_norm: The layer's gated output RMSNorm (``rmsnorm(o) * weight *
            sigmoid(gate)`` per head over ``head_v_dim``, gate rows ``[B * T,
            num_v_heads * head_v_dim]``) for the kernel to apply, or None for
            the raw output. Only kernels declaring the ``output_norm`` trait
            accept it (see ``gdn_verify_fuses_output_norm``).
        override: Optional kernel override name.
        solution: Optional kernel solution to force through normal selection.

    Returns:
        Decode output shaped ``[B, T, num_v_heads, head_v_dim]`` (q.dtype),
        normed when ``output_norm`` is given. Outputs for negative
        initial-state indices are undefined and must be ignored, including on
        the FlashInfer FP32 path.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    _, num_v_heads, head_dim, value_head_dim = _validate_householder_shapes(
        q, k, v, b, num_householder
    )
    k, v, b = _classic_householder_layout(q, k, v, b, num_householder)
    if not use_qk_l2norm and replay_payload is not None:
        # gdn_replay_commit always L2-normalizes the payload's raw keys, so it
        # would commit a different recurrent state from the one verified here.
        raise ValueError("a replay_payload verify requires use_qk_l2norm=True")
    if output_state_indices is not None:
        if output_state_indices.shape != q.shape[:2]:
            raise ValueError(
                "output_state_indices must have shape "
                f"{tuple(q.shape[:2])}, got {tuple(output_state_indices.shape)}"
            )
        if output_state_indices.dtype != torch.int32:
            raise ValueError(
                "output_state_indices must have dtype torch.int32, got "
                f"{output_state_indices.dtype}"
            )
        if intermediate_states_buffer is not None:
            raise ValueError(
                "output_state_indices and intermediate_states_buffer are "
                "mutually exclusive"
            )
        if disable_state_update:
            raise ValueError("output_state_indices requires disable_state_update=False")
    if output_state is not None:
        if output_state_indices is None:
            raise ValueError("output_state requires output_state_indices")
        if (
            output_state.shape[1:] != initial_state.shape[1:]
            or output_state.dtype != initial_state.dtype
        ):
            raise ValueError(
                "output_state must match initial_state's row shape and dtype, got "
                f"{output_state.dtype} {tuple(output_state.shape)} vs "
                f"{initial_state.dtype} {tuple(initial_state.shape)}"
            )

    if tree_ancestors is not None:
        if (
            tree_ancestors.shape != q.shape[:2]
            or tree_ancestors.dtype != torch.int64
            or not tree_ancestors.is_contiguous()
            or q.shape[1] > 64
        ):
            raise ValueError(
                f"tree_ancestors must be contiguous int64 {tuple(q.shape[:2])} with "
                f"T <= 64, got {tree_ancestors.dtype} {tuple(tree_ancestors.shape)} "
                f"strides {tree_ancestors.stride()}"
            )
        if output_state_indices is None:
            if not disable_state_update:
                raise ValueError(
                    "a draft tree without output_state_indices leaves the pool "
                    "untouched: disable_state_update must be True"
                )
            if num_householder > 1:
                # Only GDN has a ReplaySSM tree verify (chunked, or step by
                # step reloading branch states); a GDP tree must write every
                # node's state to the pool through output_state_indices.
                raise ValueError(
                    "a GDP (num_householder > 1) draft tree requires "
                    "output_state_indices; ReplaySSM tree verify is GDN-only"
                )
            if gdn_tree_verify_needs_node_states(
                q.shape[1], state_dtype=initial_state.dtype, q_dtype=q.dtype
            ) != (intermediate_states_buffer is not None):
                raise ValueError(
                    f"a ReplaySSM tree of {q.shape[1]} nodes takes an "
                    "intermediate_states_buffer exactly when "
                    "gdn_tree_verify_needs_node_states"
                )

    signature = attention_format_signature(q=q, k=k, v=v)
    output_only = (
        disable_state_update
        and intermediate_states_buffer is None
        and output_state_indices is None
        and output_state is None
    )
    if isinstance(pending_replay, GdnFlashInferReplay):
        if (
            not output_only
            or tree_ancestors is not None
            or replay_payload is not None
            or output_norm is not None
            or not use_qk_l2norm
            or override
            or solution
            or num_householder != 1
            or decay_lower_bound is not None
        ):
            # The FlashInfer verify kernel implements the GDN recurrence only.
            raise ValueError(
                "FlashInfer retained replay requires the raw output-only normalized "
                "GDN chain (num_householder=1, no decay lower bound)"
            )
        # The descriptor owns a kernel-specific state layout selected at allocation.
        from tokenspeed_kernel.thirdparty.flashinfer.gdn_fp16_history import (
            verify_fp16_history,
        )

        h = pending_replay
        return verify_fp16_history(
            q,
            k,
            v,
            a=a,
            b=b,
            A_log=A_log.float(),
            dt_bias=dt_bias.float(),
            state=h.state,
            keys=h.keys,
            updates=h.updates,
            gates=h.gates,
            pages=h.slots,
            lengths=h.lengths,
            bases=h.bases,
            output=h.output,
            scale=head_dim**-0.5 if scale is None else scale,
            flush_min=h.flush_min,
            state_pages=h.state_pages,
            packed_page_bits=h.packed_page_bits,
        )
    traits = {
        "head_dim": head_dim,
        "value_head_dim": value_head_dim,
        "verify_tokens": q.shape[1],
        "num_householder": num_householder,
        "decay_lower_bound": decay_lower_bound is not None,
        "tree": tree_ancestors is not None,
        "output_only": output_only,
        "padding_safe": _requires_padding_safe_decode(
            initial_state.dtype, output_only=output_only, solution=solution
        ),
        "chunked_chain": output_only
        and tree_ancestors is None
        and num_householder == 1
        and decay_lower_bound is None
        and _chunked_chain_supported(
            q.shape[1], head_dim, value_head_dim, initial_state.dtype
        )
        and _chain_rows_dense(q, k, v, a, b),
        "replay_payload": replay_payload is not None,
        "pending_replay": pending_replay is not None,
        "output_norm": output_norm is not None,
        "strided_state": not initial_state.is_contiguous()
        or (output_state is not None and not output_state.is_contiguous()),
    }
    extra = {}
    retained = isinstance(pending_replay, GdnRetainedReplay)
    if pending_replay is not None:
        if num_householder != 1 or decay_lower_bound is not None:
            raise ValueError(
                "pending/retained replay requires num_householder=1 and "
                "decay_lower_bound=None"
            )
        if not output_only or tree_ancestors is not None:
            raise ValueError("pending replay requires uniform output-only chain verify")
        if replay_payload is not None:
            raise ValueError(
                "pending replay consumes payload banks written by convolution"
            )
        validate = _validate_retained_replay if retained else _validate_pending_replay
        validate(pending_replay, q, k, v, a, b, initial_state, initial_state_indices)
        extra["pending_replay"] = pending_replay
    if output_norm is not None:
        if output_norm.gate.shape != (
            q.shape[0] * q.shape[1],
            num_v_heads * value_head_dim,
        ) or output_norm.weight.shape != (value_head_dim,):
            raise ValueError(
                "output_norm needs [B * T, HV * V] gate rows and a [V] weight"
            )
        extra["output_norm"] = output_norm
    if solution != "flashinfer" and not output_only:
        # Only the legacy FlashInfer solution retains its old padding contract;
        # other named solutions must still accept the actual state dtype. A
        # read-only verify keeps every dtype-compatible candidate: the legacy
        # BF16 path only reads the reserved null page for padding.
        traits["state_dtype"] = initial_state.dtype
    if output_state is not None:
        traits["separate_output_state"] = True
    if _qkv_rows_strided(q, k, v):
        traits["strided_qkv"] = True
    op = "gdn_decode_mtp"
    if retained:
        if output_norm is not None:
            raise ValueError("the retained GDN kernel returns unnormalized outputs")
        for parameter in (A_log, dt_bias):
            if parameter.shape != (v.shape[2],) or not parameter.is_contiguous():
                raise ValueError(
                    "retained GDN verify requires contiguous [HV] A_log and dt_bias"
                )
        op = "gdn_decode_mtp_retained"
        traits = {
            "state_dtype": initial_state.dtype,
            "verify_tokens": q.shape[1],
            "head_dim": head_dim,
            "value_head_dim": v.shape[-1],
            "history_capacity_32": pending_replay.records.shape[1] <= 32,
            "dense_chain_rows": _chain_rows_dense(q, k, v, a, b),
            "aligned_tma_state": (
                initial_state.data_ptr() % 16 == 0
                and initial_state.stride(0) >= v.shape[2] * v.shape[3] * head_dim
                and initial_state.stride(0) * initial_state.element_size() % 16 == 0
            ),
            "aligned_qk": (
                q.data_ptr() % 8 == 0
                and k.data_ptr() % 8 == 0
                and q.stride(1) * q.element_size() % 8 == 0
                and k.stride(1) * k.element_size() % 8 == 0
            ),
            "supported_gate_params": (
                a.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and b.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and A_log.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and dt_bias.dtype in (torch.bfloat16, torch.float16, torch.float32)
            ),
        }
    kernel = select_kernel(
        "attention",
        op,
        signature,
        traits=traits,
        solution=solution,
        override=override,
    )
    if (
        pending_replay is not None
        and not retained
        and True
        not in KernelRegistry.get()
        .get_by_name(kernel.name)
        .traits.get("pending_replay", ())
    ):
        raise ValueError("selected GDN verify kernel does not support pending replay")
    if output_norm is not None and True not in KernelRegistry.get().get_by_name(
        kernel.name
    ).traits.get("output_norm", ()):
        raise ValueError("selected GDN verify kernel does not apply an output norm")
    ShapeCapture.get().record(
        "attention",
        "gdn_decode_mtp",
        kernel.name,
        q.dtype,
        {
            "batch_size": q.shape[0],
            "seq_len": q.shape[1],
            "num_v_heads": num_v_heads,
            "head_dim": head_dim,
            "head_v_dim": value_head_dim,
            "num_householder": num_householder,
        },
    )
    with kernel_scope(
        "attention",
        "gdn_decode_mtp",
        q.dtype,
        kernel_name=kernel.name,
        batch_size=q.shape[0],
        seq_len=q.shape[1],
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        head_v_dim=value_head_dim,
    ):
        if not retained:
            extra.update(
                disable_state_update=disable_state_update,
                intermediate_states_buffer=intermediate_states_buffer,
                output_state_indices=output_state_indices,
                output_state=output_state,
                tree_ancestors=tree_ancestors,
                replay_payload=replay_payload,
                num_householder=num_householder,
                decay_lower_bound=decay_lower_bound,
            )
        return kernel(
            q=q,
            k=k,
            v=v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            **extra,
        )


def gdn_chain_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    num_householder: int,
    decay_lower_bound: float | None,
    scale: float | None,
    use_qk_l2norm: bool,
    override: str | None = None,
    solution: str | None = None,
) -> torch.Tensor:
    """Read-only chain verify of whole windows from the committed states, in the chunked form.

    Args:
        q: Query ``[B, T, num_q_heads, head_dim]``, ``T <= 16``, request-major rows.
        k: Key tensor shaped like ``q``.
        v: Value tensor shaped ``[B, T, num_v_heads, head_v_dim]``, dense heads.
        A_log: Log decay parameter shaped ``[num_v_heads]``.
        a: Input-dependent decay shaped ``[B, T, num_v_heads]``, unit head stride.
        dt_bias: Decay bias shaped ``[num_v_heads]``.
        b: Update-gate (beta) input shaped like ``a``.
        initial_state: K-last 16-bit pool ``[pages, num_v_heads, head_v_dim, head_dim]``.
        initial_state_indices: Per-request page ``[B]``; negative marks padding (zero outputs).
        num_householder: Number of Householder delta updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.
        scale: Attention scale; ``None`` uses ``head_dim ** -0.5``.
        use_qk_l2norm: Whether to L2-normalize q and k in the kernel.
        override: Optional kernel override name.
        solution: Optional kernel solution to force through normal selection.

    Returns:
        Verify output shaped ``[B, T, num_v_heads, head_v_dim]`` (q.dtype).
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    _, num_v_heads, head_dim, value_head_dim = _validate_householder_shapes(
        q, k, v, b, num_householder
    )
    k, v, b = _classic_householder_layout(q, k, v, b, num_householder)
    signature = attention_format_signature(q=q, k=k, v=v)
    kernel = select_kernel(
        "attention",
        "gdn_chain_verify",
        signature,
        traits={
            "head_dim": head_dim,
            "num_householder": num_householder,
            "decay_lower_bound": decay_lower_bound is not None,
            "strided_state": not initial_state.is_contiguous(),
        },
        solution=solution,
        override=override,
    )
    with kernel_scope(
        "attention",
        "gdn_chain_verify",
        q.dtype,
        kernel_name=kernel.name,
        batch_size=q.shape[0],
        seq_len=q.shape[1],
        num_v_heads=num_v_heads,
        head_dim=head_dim,
        head_v_dim=value_head_dim,
    ):
        return kernel(
            q=q,
            k=k,
            v=v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            num_householder=num_householder,
            decay_lower_bound=decay_lower_bound,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
        )


def validate_replay_commit_setup(
    payload: torch.Tensor,
    parameters: torch.Tensor,
    *,
    geometry: tuple[int, int, int, int],
    state_dtype: torch.dtype,
    num_householder: int,
    decay_lower_bound: float | None,
) -> None:
    """Validate fixed GDN/GDP/Mamba2 replay storage when the workspace is created.

    Call again after replacing the workspace. Metadata allocation supplies
    contiguous uint64 address, int64 stride, and int32 index tables on the
    payload device; execution checks their current row counts.

    Args:
        payload: Contiguous packed K/V/a/b storage shaped [layers, rows, width].
        parameters: FP32 A_log/dt_bias table shaped [layers, 2, value_heads].
        geometry: (key_heads, value_heads, key_dim, value_dim).
        state_dtype: Element dtype shared by every recurrent-state pool.
        num_householder: Number of Householder delta updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    num_k_heads, num_v_heads, head_k_dim, head_v_dim = geometry
    if num_v_heads <= 0 or num_k_heads <= 0 or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be divisible by num_k_heads")
    if head_k_dim <= 0 or head_v_dim <= 0:
        raise ValueError("replay head dimensions must be positive")
    if state_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"unsupported replay state dtype: {state_dtype}")

    payload_width = (
        num_k_heads * num_householder * head_k_dim
        + num_v_heads * num_householder * head_v_dim
        + num_v_heads * (1 + num_householder)
    )
    if (
        payload.ndim != 3
        or payload.shape[-1] != payload_width
        or not payload.is_contiguous()
    ):
        raise ValueError(
            f"replay payload must be contiguous [L, rows, {payload_width}]"
        )
    if parameters.shape != (payload.shape[0], 2, num_v_heads):
        raise ValueError(
            "replay parameters must have shape "
            f"{(payload.shape[0], 2, num_v_heads)}, got {tuple(parameters.shape)}"
        )
    if (
        parameters.dtype != torch.float32
        or parameters.device != payload.device
        or not parameters.is_contiguous()
    ):
        raise ValueError(
            "replay parameters must be contiguous FP32 on the payload device"
        )


def gdn_decode_supports(
    op: str,
    dtype: torch.dtype,
    *,
    state_dtype: torch.dtype,
    traits: dict[str, int | bool],
    trait: str,
    solution: str | None,
) -> bool:
    """Whether the kernel a GDN decode op selects by default also accepts a
    feature, so a caller can use it without changing the selected kernel.

    Args:
        op: ``"gdn_decode_step"`` or ``"gdn_decode_mtp"``.
        dtype: q/k/v dtype.
        state_dtype: Recurrent-state pool dtype, used by MTP selection and for
            safe padding selection.
        traits: The same geometry and execution traits as the actual decode
            call, including ``head_dim`` and ``value_head_dim``. MTP also
            includes ``verify_tokens``, ``output_only`` and ``tree``.
        trait: ``"separate_output_state"`` (an ``output_state`` pool) or
            ``"strided_qkv"`` (q/k/v rows spaced wider than one packed
            ``q | k | v`` row, with contiguous heads; such kernels read a/b by
            stride too), or ``"strided_state"`` (dense K-last pages separated
            by a physical row stride).
        solution: The solution the caller forces, or ``None``.

    Returns:
        ``True`` when the default selection and the selection requiring
        ``trait`` pick the same kernel.
    """
    return (
        _gdn_decode_feature_kernel(
            op,
            dtype,
            state_dtype=state_dtype,
            traits=traits,
            trait=trait,
            solution=solution,
        )
        is not None
    )


def _gdn_decode_feature_kernel(
    op: str,
    dtype: torch.dtype,
    *,
    state_dtype: torch.dtype,
    traits: dict[str, int | bool],
    trait: str,
    solution: str | None,
) -> str | None:
    """The kernel both the default selection and the one requiring ``trait``
    pick (see ``gdn_decode_supports``), or None when they differ."""
    probe = torch.empty(0, dtype=dtype, device="meta")
    signature = attention_format_signature(q=probe, k=probe, v=probe)
    traits = dict(traits)
    output_only = op == "gdn_decode_mtp" and traits["output_only"]
    traits.setdefault(
        "padding_safe",
        _requires_padding_safe_decode(
            state_dtype,
            output_only=output_only,
            solution=solution,
        ),
    )
    if solution != "flashinfer" and not output_only:
        # Mirror the op's own state-dtype trait; read-only verifies keep every
        # dtype-compatible candidate (see gdn_decode_mtp).
        traits.setdefault("state_dtype", state_dtype)
    if op == "gdn_decode_mtp":
        traits.setdefault(
            "chunked_chain",
            traits["output_only"]
            and not traits["tree"]
            and traits.get("num_householder", 1) == 1
            and not traits.get("decay_lower_bound", False)
            and _chunked_chain_supported(
                traits["verify_tokens"],
                traits["head_dim"],
                traits["value_head_dim"],
                state_dtype,
            ),
        )
        traits.setdefault("replay_payload", False)
        traits.setdefault("pending_replay", False)
        traits.setdefault("output_norm", False)
    try:
        default = select_kernel(
            "attention",
            op,
            signature,
            traits=traits,
            solution=solution,
        )
        featured = select_kernel(
            "attention",
            op,
            signature,
            traits={**traits, trait: True},
            solution=solution,
        )
    except NoKernelFoundError:
        return None
    return default.name if default.name == featured.name else None


def gdn_verify_fuses_output_norm(
    dtype: torch.dtype,
    *,
    state_dtype: torch.dtype,
    traits: dict[str, int | bool],
    solution: str | None,
) -> bool:
    """Whether the kernel ``gdn_decode_mtp`` selects by default for a verify
    also applies the layer's gated output RMSNorm (its ``output_norm``).

    Args:
        dtype: q/k/v dtype.
        state_dtype: Recurrent-state pool dtype.
        traits: The verify call's traits, as for ``gdn_decode_supports``.
        solution: The solution the caller forces, or ``None``.

    Returns:
        ``True`` when that kernel declares the ``output_norm`` trait and stays
        selected with it.
    """
    kernel_name = _gdn_decode_feature_kernel(
        "gdn_decode_mtp",
        dtype,
        state_dtype=state_dtype,
        traits=traits,
        trait="output_norm",
        solution=solution,
    )
    # Undeclared traits do not filter kernels: check the declaration itself.
    return kernel_name is not None and True in KernelRegistry.get().get_by_name(
        kernel_name
    ).traits.get("output_norm", ())


def validate_replay_commit_args(
    payload: torch.Tensor,
    parameters: torch.Tensor,
    *,
    state_addresses: torch.Tensor,
    state_row_strides: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    accepted_length: torch.Tensor,
    draft_token_num: int,
    geometry: tuple[int, int, int, int],
    state_dtype: torch.dtype,
) -> bool:
    """Validate the current replay batch against a prepared workspace.

    ``validate_replay_commit_setup`` owns fixed payload/parameter geometry,
    dtype and layout. Keep this signature shared by the GDN and Mamba2 entries;
    metadata allocation supplies contiguous tables on the payload device.

    Returns:
        ``False`` when there is no layer or request to replay.
    """
    num_layers = payload.shape[0]
    batch_size = accepted_length.numel()
    if num_layers == 0 or batch_size == 0:
        return False
    if draft_token_num <= 0:
        raise ValueError("draft_token_num must be positive")
    if payload.shape[1] < batch_size * draft_token_num:
        raise ValueError("replay payload has insufficient token capacity")
    if state_addresses.shape != (num_layers,) or state_row_strides.shape != (
        num_layers,
    ):
        raise ValueError(
            "replay address and stride tables must have one entry per layer"
        )
    expected_indices = (num_layers, batch_size)
    if (
        read_indices.shape != expected_indices
        or write_indices.shape != expected_indices
    ):
        raise ValueError(
            f"replay read/write indices must have shape {expected_indices}"
        )
    if accepted_length.ndim != 1:
        raise ValueError("accepted_length must be one-dimensional")
    return True


def gdn_pending_metadata(
    *,
    operation: str,
    buffers: dict[str, torch.Tensor],
    input_slots: torch.Tensor,
    input_frontier: torch.Tensor,
    input_stopped: torch.Tensor,
    input_accepted: torch.Tensor,
    input_reads: torch.Tensor,
    input_writes: torch.Tensor,
    batch: int,
    requested: int,
    verify_width: int,
) -> None:
    """Dispatch stream-ordered pending ownership metadata.

    ``buffers`` is the stable workspace allocated by GdnPendingState; each
    operation writes only its defined metadata fields. ``batch`` and
    ``requested`` are runtime counts.
    No operation reads recurrent states or synchronizes with the host.

    Args:
        operation: One of begin, snapshot, dropouts, retire, accept_facts,
            accept, materialize, select_slots, or discard_slots.
        buffers: Stable device slot records, two batch metadata banks,
            current row mappings and group indices; payload determines dtype.
        input_slots: Current padded request slots for snapshot, or requested
            unique slots for select_slots and discard_slots.
        input_frontier: Slot-indexed logical cache lengths for snapshot/facts.
        input_stopped: Slot-indexed stop flags for accept_facts.
        input_accepted: Current batch's stop-truncated accepted lengths.
        input_reads: Group-major state read indices for snapshot, or layer-major
            accepted state read indices for accept.
        input_writes: Layer-major accepted state destinations for accept.
        batch: Current padded request count for snapshot/accept.
        requested: Number of slots for select_slots or discard_slots.
        verify_width: Tokens in the current verify window.

    Returns:
        None. Updates the workspace metadata on the current stream.
    """
    signature = attention_format_signature(
        q=buffers["payload"], k=buffers["payload"], v=buffers["payload"]
    )
    kernel = select_kernel("attention", "gdn_pending_metadata", signature)
    kernel(
        operation=operation,
        buffers=buffers,
        input_slots=input_slots,
        input_frontier=input_frontier,
        input_stopped=input_stopped,
        input_accepted=input_accepted,
        input_reads=input_reads,
        input_writes=input_writes,
        batch=batch,
        requested=requested,
        verify_width=verify_width,
    )


def gdn_retained_conv_update(
    qkv: torch.Tensor,
    weights: torch.Tensor,
    *,
    conv_state: torch.Tensor,
    ring: torch.Tensor,
    heads: torch.Tensor,
    slots: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    verify_width: int,
    activation: str | None,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Convolve the verify window and save its raw candidates in execution slots.

    `heads` encodes each row's next ring position plus one, or zero to seed
    from `read_indices` in the dense `conv_state`. `write_indices` and
    `query_start_loc` select the live rows. Returns the convolved packed QKV.
    """
    kernel = select_kernel(
        "attention",
        "gdn_retained_conv_update",
        attention_format_signature(q=qkv, k=qkv, v=qkv),
    )
    return kernel(
        qkv,
        weights,
        conv_state=conv_state,
        ring=ring,
        heads=heads,
        slots=slots,
        read_indices=read_indices,
        write_indices=write_indices,
        query_start_loc=query_start_loc,
        verify_width=verify_width,
        activation=activation,
        bias=bias,
    )


def gdn_retained_round(
    records: torch.Tensor,
    ring: torch.Tensor,
    *,
    slot_state: torch.Tensor,
    slots: torch.Tensor,
    read_pages: torch.Tensor,
    write_pages: torch.Tensor,
    request_slots: torch.Tensor,
    stopped: torch.Tensor | None,
    accepted: torch.Tensor | None,
    prepared_lengths: torch.Tensor,
    prepared_heads: torch.Tensor,
    state_addresses: torch.Tensor,
    state_strides: torch.Tensor,
    conv_addresses: torch.Tensor,
    conv_strides: torch.Tensor,
    group_indices: torch.Tensor,
    geometry: tuple[int, int, int, int],
    state_dtype: torch.dtype,
    verify_width: int,
    taps: int,
    fold_stream: torch.cuda.Stream | None = None,
    fold_ready_event: torch.cuda.Event | None = None,
    fold_done_event: torch.cuda.Event | None = None,
    round_scratch: torch.Tensor | None = None,
    round_count: torch.Tensor | None = None,
    source_slots: torch.Tensor | None = None,
    actual_bs_dev: torch.Tensor | None = None,
    mask_zero_counts: bool = False,
) -> None:
    """Prepare or commit a retained round across layers.

    The records and convolution ring are indexed by layer and execution slot.
    Page tables are group-major, with `group_indices` mapping each layer to
    its group. Pool addresses and strides describe the recurrent and convolution
    pages. Geometry gives the key/value head counts and dimensions; the verify
    width and number of convolution taps describe the current window.

    With `accepted` and `stopped` absent, prepare the per-row lengths and heads
    and copy or fold the dense bases into the live pages. Otherwise use the
    prepared metadata to advance the slot state and write the recurrent state
    and convolution windows for stopped requests. `request_slots` indexes the
    stop flags. All updates are in place.

    Optional `actual_bs_dev` is a one-element device int32 live row count.
    Prepare clears padded lengths and heads. With `source_slots` (prepare
    only), it also copies live execution slots into `slots` and zeros its
    padding. Neither stage folds or publishes padded rows. Use unit-stride
    batch vectors and group-major pages with contiguous rows. Set
    `mask_zero_counts` for final sampler counts to skip zero-token commits.
    Otherwise acceptance retains at least one token per live row.
    """
    if (accepted is None) != (stopped is None):
        raise ValueError("GDN acceptance requires both accepted lengths and stop flags")
    signature = attention_format_signature(q=records, k=records, v=records)
    kernel = select_kernel("attention", "gdn_retained_round", signature)
    kernel(
        records,
        ring,
        slot_state=slot_state,
        slots=slots,
        read_pages=read_pages,
        write_pages=write_pages,
        request_slots=request_slots,
        stopped=stopped,
        accepted=accepted,
        prepared_lengths=prepared_lengths,
        prepared_heads=prepared_heads,
        state_addresses=state_addresses,
        state_strides=state_strides,
        conv_addresses=conv_addresses,
        conv_strides=conv_strides,
        group_indices=group_indices,
        geometry=geometry,
        state_dtype=state_dtype,
        verify_width=verify_width,
        taps=taps,
        fold_stream=fold_stream,
        fold_ready_event=fold_ready_event,
        fold_done_event=fold_done_event,
        round_scratch=round_scratch,
        round_count=round_count,
        source_slots=source_slots,
        actual_bs_dev=actual_bs_dev,
        mask_zero_counts=mask_zero_counts,
    )


def gdn_retained_prefill(
    records: torch.Tensor,
    ring: torch.Tensor,
    *,
    slot_state: torch.Tensor,
    slots: torch.Tensor,
    initial: torch.Tensor,
    has_history: torch.Tensor,
    conv: torch.Tensor,
    live_pages: torch.Tensor,
    geometry: tuple[int, int, int, int],
) -> None:
    """Restore one layer's prefill inputs in place.

    `records` and `ring` are this layer's retained arenas. `slot_state` holds
    accepted counts and encoded ring heads. `slots` maps prefill rows to
    execution slots. Restore recurrent history into the gathered `initial`
    tensor and accepted convolution taps into `conv` at `live_pages`.
    Set `has_history` for restored rows. `geometry` gives the head counts and dimensions.
    """
    signature = attention_format_signature(q=records, k=records, v=records)
    kernel = select_kernel("attention", "gdn_retained_prefill", signature)
    kernel(
        records,
        ring,
        slot_state=slot_state,
        slots=slots,
        initial=initial,
        has_history=has_history,
        conv=conv,
        live_pages=live_pages,
        geometry=geometry,
    )


def gdn_retained_conv_writeback(
    ring: torch.Tensor,
    *,
    slots: torch.Tensor,
    heads: torch.Tensor,
    pages: torch.Tensor,
    selected: torch.Tensor,
    conv_addresses: torch.Tensor,
    conv_strides: torch.Tensor,
    group_indices: torch.Tensor,
    taps: int,
) -> None:
    """Write accepted ring taps into group-major State pages.

    `ring` stores [layers, slots, rows, channels]. Each row's `heads` entry
    encodes its next position plus one or zero to skip it. `selected`
    lists the selected rows followed by the count at the end. The destination
    pools are described by their device addresses and three element strides.
    `group_indices` maps each layer to its page table row.
    The operation updates those pools in place and returns None.
    """
    signature = attention_format_signature(q=ring, k=ring, v=ring)
    kernel = select_kernel("attention", "gdn_retained_conv_writeback", signature)
    kernel(
        ring,
        slots=slots,
        heads=heads,
        pages=pages,
        selected=selected,
        conv_addresses=conv_addresses,
        conv_strides=conv_strides,
        group_indices=group_indices,
        taps=taps,
    )


def gdn_retained_commit(
    records: torch.Tensor,
    *,
    slots: torch.Tensor,
    lengths: torch.Tensor,
    state_addresses: torch.Tensor,
    state_row_strides: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    request_mask: torch.Tensor | None,
    request_workspace: torch.Tensor,
    geometry: tuple[int, int, int, int],
    state_dtype: torch.dtype,
    group_indices: torch.Tensor | None = None,
) -> None:
    """Materialize accepted GDN records across layers and requests.

    Args:
        records: Contiguous FP32 [layers, slots, capacity, width] records in
            the format of GdnRetainedReplay.
        slots: Per-request execution slot IDs.
        lengths: Per-request accepted record counts.
        state_addresses: One uint64 recurrent pool address per layer.
        state_row_strides: One int64 pool page stride per layer, in elements.
        read_indices: [groups, requests] source pages.
        write_indices: [groups, requests] destination pages, nonpositive to skip.
        request_mask: Device bool selection, or None for a precompacted selection.
        request_workspace: Device int32 [requests + 1] selection storage with
            the count at the end. When a mask is given it is compacted here.
        geometry: Number of key heads, value heads, key dim and value dim.
        state_dtype: Element dtype of the recurrent pools.
        group_indices: Group row per layer, or None for one page table row per layer.

    Returns:
        None. Writes only the selected destination pages.
    """
    batch = slots.numel()
    heads, value_heads, key_dim, value_dim = geometry
    layers = records.shape[0]
    width = heads * key_dim + value_heads * (value_dim + 1)
    if (
        records.ndim != 4
        or records.shape[-1] != width
        or slots.shape != (batch,)
        or lengths.shape != (batch,)
        or read_indices.ndim != 2
        or read_indices.shape[1] != batch
        or read_indices.shape != write_indices.shape
        or group_indices is None
        and read_indices.shape[0] != layers
        or group_indices is not None
        and group_indices.shape != (layers,)
        or state_addresses.shape != (layers,)
        or state_row_strides.shape != (layers,)
        or request_workspace.shape != (batch + 1,)
        or request_mask is not None
        and request_mask.shape != (batch,)
    ):
        raise ValueError("incompatible GDN retained replay tables")
    tensors = (
        (records, torch.float32),
        (slots, torch.int64),
        (lengths, torch.int32),
        (state_addresses, torch.uint64),
        (state_row_strides, torch.int64),
        (request_workspace, torch.int32),
    )
    if group_indices is not None:
        tensors += ((group_indices, torch.int64),)
    if request_mask is not None:
        tensors += ((request_mask, torch.bool),)
    if any(
        table.dtype != torch.int32
        or table.device != records.device
        or table.stride(1) != 1
        for table in (read_indices, write_indices)
    ) or any(
        tensor.dtype != dtype
        or tensor.device != records.device
        or not tensor.is_contiguous()
        for tensor, dtype in tensors
    ):
        raise ValueError(
            "GDN retained replay needs contiguous page rows and operands on the records device"
        )
    if batch == 0:
        return
    signature = attention_format_signature(q=records, k=records, v=records)
    kernel = select_kernel("attention", "gdn_retained_commit", signature)
    with kernel_scope(
        "attention",
        "gdn_retained_commit",
        records.dtype,
        kernel_name=kernel.name,
        batch_size=batch,
    ):
        kernel(
            records=records,
            slots=slots,
            lengths=lengths,
            state_addresses=state_addresses,
            state_row_strides=state_row_strides,
            read_indices=read_indices,
            write_indices=write_indices,
            request_mask=request_mask,
            request_workspace=request_workspace,
            geometry=geometry,
            state_dtype=state_dtype,
            group_indices=group_indices,
        )


def gdn_replay_commit(
    payload: torch.Tensor,
    parameters: torch.Tensor,
    *,
    state_addresses: torch.Tensor,
    state_row_strides: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    accepted_length: torch.Tensor,
    request_mask: torch.Tensor | None,
    selected_requests: torch.Tensor | None,
    request_workspace: torch.Tensor | None = None,
    draft_token_num: int,
    verify_window: int | None = None,
    geometry: tuple[int, int, int, int],
    state_dtype: torch.dtype,
    rows_aligned: bool,
    num_householder: int,
    decay_lower_bound: float | None,
    override: str | None = None,
    solution: str | None = None,
) -> None:
    """Replay every GDN / GDP layer's accepted prefix in one batched commit.

    K/V/a/b share one layer-major allocation. Recurrent slabs may remain
    physically disjoint: ``state_addresses`` and ``state_row_strides`` expose
    them as a layer-indexed table to the kernel. Each program decodes its
    layer, request, and value-head coordinates and writes only the final
    accepted state.

    Args:
        payload: Contiguous packed K/V/a/b storage shaped
            ``[L, token_capacity, H*n*K + HV*n*V + (1+n)*HV]``. The first
            ``B*T`` rows of each layer hold the current request-major verify
            window.
        parameters: FP32 A_log/dt_bias table shaped ``[L, 2, HV]``.
        state_addresses: uint64 base-address table shaped ``[L]`` for the
            K-last recurrent-state pools.
        state_row_strides: int64 row strides in elements, shaped ``[L]``.
        read_indices: Committed-state pages shaped ``[L, B]``.
        write_indices: Accepted-state destination pages shaped ``[L, B]``.
        accepted_length: Accepted verified-token count per request, shaped ``[B]``.
        request_mask: Optional contiguous device bool [B] selection. Unselected
            CTAs skip before reading the state or payload.
        selected_requests: Optional precompacted device int32 [B+1] selection.
            The first count entries contain unique row indices and the last
            entry contains the count. Specify at most one selection.
        request_workspace: Optional device int32 [B+1] compaction scratch.
            Omission allocates scratch for this call. Requires request_mask.
        draft_token_num: Number of verify positions per request (``T``).
        verify_window: The verify window that ``T`` narrows, at least ``T``
            (``None``: ``T``). The solution picks its kernel from the window,
            so every narrower verify of a window replays on the kernel the
            window's verify compiled.
        geometry: ``(num_k_heads, num_v_heads, head_k_dim, head_v_dim)``.
        state_dtype: Element dtype shared by all recurrent-state pools.
        rows_aligned: Whether every pool base address and row stride is a
            multiple of 16 bytes, as the caller knows from its host-side pool
            tables. Passed to the selected solution; the Triton one may then
            take its pipelined kernel.
        num_householder: Number of Householder delta updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    if verify_window is not None and verify_window < draft_token_num:
        raise ValueError(
            f"verify_window {verify_window} is below draft_token_num {draft_token_num}"
        )
    if not validate_replay_commit_args(
        payload,
        parameters,
        state_addresses=state_addresses,
        state_row_strides=state_row_strides,
        read_indices=read_indices,
        write_indices=write_indices,
        accepted_length=accepted_length,
        draft_token_num=draft_token_num,
        geometry=geometry,
        state_dtype=state_dtype,
    ):
        return
    if request_mask is not None and (
        request_mask.shape != accepted_length.shape
        or request_mask.dtype != torch.bool
        or request_mask.device != payload.device
        or not request_mask.is_contiguous()
    ):
        raise ValueError("request_mask must be contiguous device bool [B]")
    if request_workspace is not None and (
        request_mask is None
        or request_workspace.shape != (accepted_length.numel() + 1,)
        or request_workspace.dtype != torch.int32
        or request_workspace.device != payload.device
        or not request_workspace.is_contiguous()
    ):
        raise ValueError(
            "request_workspace requires a mask and contiguous device int32 [B+1]"
        )
    if selected_requests is not None and (
        request_mask is not None
        or selected_requests.shape != (accepted_length.numel() + 1,)
        or selected_requests.dtype != torch.int32
        or selected_requests.device != payload.device
        or not selected_requests.is_contiguous()
    ):
        raise ValueError(
            "selected_requests requires no mask and contiguous device int32 [B+1]"
        )
    num_layers = payload.shape[0]
    batch_size = accepted_length.numel()
    num_k_heads, num_v_heads, head_k_dim, head_v_dim = geometry

    signature = attention_format_signature(q=payload, k=payload, v=payload)
    kernel = select_kernel(
        "attention",
        "gdn_replay_commit",
        signature,
        traits={
            "flat_state": True,
            "num_householder": num_householder,
            "decay_lower_bound": decay_lower_bound is not None,
        },
        solution=solution,
        override=override,
    )
    with kernel_scope(
        "attention",
        "gdn_replay_commit",
        payload.dtype,
        kernel_name=kernel.name,
        batch_size=batch_size,
        seq_len=draft_token_num,
        num_layers=num_layers,
        num_v_heads=num_v_heads,
        head_dim=head_k_dim,
        head_v_dim=head_v_dim,
    ):
        kernel(
            payload=payload,
            parameters=parameters,
            state_addresses=state_addresses,
            state_row_strides=state_row_strides,
            read_indices=read_indices,
            write_indices=write_indices,
            accepted_length=accepted_length,
            request_mask=request_mask,
            request_workspace=request_workspace,
            selected_requests=selected_requests,
            draft_token_num=draft_token_num,
            verify_window=verify_window,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            state_dtype=state_dtype,
            rows_aligned=rows_aligned,
            num_householder=num_householder,
            decay_lower_bound=decay_lower_bound,
        )


def gdn_replay_commit_supported(
    dtype: torch.dtype = torch.bfloat16,
    *,
    num_householder: int,
    decay_lower_bound: float | None,
    solution: str | None = None,
) -> bool:
    """Whether ReplaySSM can replace per-draft GDN/GDP recurrent-state scratch.

    Args:
        dtype: Activation dtype used by the target verify pass.
        num_householder: Number of Householder delta updates per real token.
        decay_lower_bound: Optional minimum log-decay clamp, or ``None``.
        solution: Optional registered solution restriction.

    Returns:
        ``True`` when a compatible GDN replay kernel is registered for the
        current platform.
    """
    _validate_gdp_params(num_householder, decay_lower_bound)
    probe = torch.empty(0, dtype=dtype, device="meta")
    signature = attention_format_signature(q=probe, k=probe, v=probe)
    try:
        select_kernel(
            "attention",
            "gdn_replay_commit",
            signature,
            traits={
                "flat_state": True,
                "num_householder": num_householder,
                "decay_lower_bound": decay_lower_bound is not None,
            },
            solution=solution,
        )
    except NoKernelFoundError:
        return False
    return True


# Backend registration (side-effect imports)
# isort: off
import tokenspeed_kernel.ops.attention.gdn.flashinfer  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.gdn.gluon  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.gdn.packed_triton  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.gdn.triton  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.gdn.cute_dsl  # noqa: E402,F401

# isort: on

__all__ = [
    "GDN_CHAIN_VERIFY_MAX_TOKENS",
    "GDN_TREE_VERIFY_CHUNKED_MIN_NODES",
    "GDN_TREE_VERIFY_CHUNKED_MIN_NODES_BF16",
    "GDN_TREE_VERIFY_CHUNKED_MAX_NODES",
    "GdnCheckpointLayout",
    "GdnChunkPrefillResult",
    "GdnPrefillStatePages",
    "GDN_STATE_CHECKPOINT_GRANULARITY",
    "GdnChainVerifyForm",
    "GdnStateCheckpoints",
    "GdnConvolutionPendingReplay",
    "GdnPendingReplay",
    "GdnRetainedReplay",
    "gdn_chain_verify",
    "gdn_chain_verify_form",
    "gdn_chain_verify_supported",
    "gdn_chunk_prefill",
    "gdn_chunk_prefill_capturable",
    "gdn_chunk_prefill_stores_state_checkpoints",
    "gdn_chunk_prefill_supports_state_pages",
    "gdn_decode_step",
    "gdn_decode_mtp",
    "gdn_decode_supports",
    "gdn_pending_metadata",
    "gdn_pending_replay_supported",
    "gdn_retained_commit",
    "gdn_retained_conv_update",
    "gdn_retained_conv_writeback",
    "gdn_retained_prefill",
    "gdn_retained_round",
    "gdn_retained_replay_supported",
    "gdn_replay_commit",
    "gdn_replay_commit_supported",
    "gdn_tree_verify_chunked_min_nodes",
    "gdn_tree_verify_needs_node_states",
    "gdn_verify_fuses_output_norm",
    "validate_replay_commit_args",
    "validate_replay_commit_setup",
    "warmup_gdn_prefill_checkpoints",
]
