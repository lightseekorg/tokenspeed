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

"""CuTe DSL kernels of the DSA indexer.

``gvr_decode_topk`` and ``gvr_prefill_topk`` wrap TensorRT-LLM's self-sampling
GVR exact top-k (``thirdparty/cute_dsl/gvr_topk``) on SM 10.0, 10.3 and 10.7,
for FP32 or BF16 logits; the DeepGEMM decode, prefill and KVP candidate leaves
and the KPool decode select with them there. They share one persistent
workspace per device, allocated in the zeroed state region the runtime
registers (``tokenspeed_kernel.workspace``).

``cute_dsl_dsa_decode_topk`` is the registered fused ``dsa_decode_topk`` leaf
(README, "Fused decode top-k"): the paged FP32 logits and the exact top-k of a
decode step in two launches, selected only by ``solution="cute_dsl"``.

``cute_dsl_dsa_decode_front`` is the registered ``dsa_decode_front`` leaf
(README, "Fused decode front"): a Kimi-K3.1 TP8 decode round's q_a / kv_a
RMSNorm, stacked [q_b; wq_b] projection, index query quantization and index-K
write in one cluster launch.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.compile_monitor import is_serving

# The package defines SLOT_ORDERS before importing its leaves.
from tokenspeed_kernel.ops.attention.dsa import SLOT_ORDERS
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    quantize_index_query_weights,
)
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "DECODE_FRONT_MAX_ROWS",
    "decode_front_rows_supported",
    "gvr_decode_topk",
    "gvr_prefill_topk",
    "has_gvr_topk",
    "warmup_gvr_prefill_topk",
]


if current_platform().is_hopper:
    try:
        import cutlass.cute  # noqa: F401
    except ImportError:
        pass
    else:
        from tokenspeed_kernel.ops.attention.dsa._cute_dsl import (  # noqa: F401
            sm90_bf16_dsa_score,
        )


def _ts_supported_arch() -> bool:
    """Whether the fused Blackwell DSA kernels can run.

    Returns False if platform detection raises (e.g. CPU-only host) so callers
    fall back transparently.
    """
    try:
        p = current_platform()
    except Exception:
        return False
    if not p.is_nvidia:
        return False
    sm = p.arch_version.major * 10 + p.arch_version.minor
    return sm >= 100


# TensorRT-LLM's self-sampling GVR exact top-k (thirdparty/cute_dsl/gvr_topk).
# Its plans also cover Hopper (SM 9.0), where TokenSpeed has not measured them
# against the leaves' other selectors.
_GVR_TOPK_ARCHS = frozenset(
    {ArchVersion(10, 0), ArchVersion(10, 3), ArchVersion(10, 7)}
)
_gvr_host = None
if _ts_supported_arch() and current_platform().arch_version in _GVR_TOPK_ARCHS:
    from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk import (
        gvr_topk_decode_self_sampling_host as _gvr_host,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk.workspace import gvr_workspace


def has_gvr_topk() -> bool:
    """Whether the production DSA and KPool leaves select with GVR."""
    return _gvr_host is not None


def gvr_decode_topk(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_len_per_req: int,
    max_seq_len: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Exact per-row top-k of decode indexer logits with the self-sampling GVR.

    Each row's selected values are exact; among keys tied at the threshold any
    may be selected. The row count fixes GVR's decode plan, so under kernel
    warmup the call first runs every smaller multiple of ``q_len_per_req`` rows
    of ``logits`` that is not compiled yet: a warmup decode at the largest batch
    compiles every batch. CUDA graph capture also prepares its decode batch sizes.
    A serving batch without a decode plan, such as an eager batch above the
    largest CUDA graph, selects through GVR's prefill plans
    (``_gvr_decode_topk_via_prefill``). Once those plans are warm, serving does
    not compile new per-batch decode plans. A prefill-only startup that bypasses
    GVR can leave the first eager serving call to compile prefill plans.

    Args:
        logits: FP32 or BF16 ``[requests * q_len_per_req, columns]`` scores with
            unit column stride, a row stride divisible by 4 (FP32) or 8 (BF16)
            and a 16-byte aligned base. Row ``r`` holds verify row
            ``r % q_len_per_req`` of request ``r // q_len_per_req``, whose
            candidates are its first ``seq_lens[r // q_len_per_req] -
            q_len_per_req + 1 + r % q_len_per_req`` columns.
        seq_lens: int32 ``[requests]`` context lengths.
        q_len_per_req: Query rows per request.
        max_seq_len: Upper bound of every row's candidate count, fixed for the
            server (the block-table capacity); it picks the launch plan.
        out: Contiguous, 16-byte aligned int32 ``[rows, topk]`` output.

    Returns:
        ``out``: each row's selected columns in no particular order; a row of at
        most ``topk`` candidates gets ``0 .. n - 1`` and then ``-1``.

    Raises:
        RuntimeError: Under CUDA graph capture, when no eager call has
            allocated the device's workspace or compiled this batch's decode
            plan; run one eager call (kernel warmup) before capture.
    """
    workspace = gvr_workspace(logits.device)
    pdl = pdl_enabled()
    if not _gvr_host.varlen_ready(
        logits, out, q_len_per_req, max_seq_len=max_seq_len, pdl=pdl
    ):
        if is_serving():
            return _gvr_decode_topk_via_prefill(
                logits,
                seq_lens,
                q_len_per_req=q_len_per_req,
                max_seq_len=max_seq_len,
                out=out,
            )
        if not torch.cuda.is_current_stream_capturing():
            # The plans of serving's batches without a decode plan
            # (_gvr_decode_topk_via_prefill); once per top-k width and dtype.
            warmup_gvr_prefill_topk(out.shape[1], logits.dtype, logits.device, pdl=pdl)
    if is_warming_up():
        for rows in range(q_len_per_req, logits.shape[0], q_len_per_req):
            if not _gvr_host.varlen_ready(
                logits[:rows],
                out[:rows],
                q_len_per_req,
                max_seq_len=max_seq_len,
                pdl=pdl,
            ):
                _gvr_host.run_varlen(
                    logits[:rows],
                    seq_lens[: rows // q_len_per_req],
                    out[:rows],
                    next_n=q_len_per_req,
                    compress_ratio=1,
                    max_seq_len=max_seq_len,
                    workspace=workspace,
                    pdl=pdl,
                )
    _gvr_host.run_varlen(
        logits,
        seq_lens,
        out,
        next_n=q_len_per_req,
        compress_ratio=1,
        max_seq_len=max_seq_len,
        workspace=workspace,
        pdl=pdl,
    )
    return out


def _gvr_decode_topk_via_prefill(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_len_per_req: int,
    max_seq_len: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """``gvr_decode_topk`` of a serving batch without a decode plan.

    GVR's decode plans follow the row count. This fallback uses prefill plans,
    keyed by the row count's tier and a power-of-two bucket of ``max_seq_len``.
    Once those plans are warm, new serving batch shapes need no decode-plan
    compilation. A startup that never reaches GVR may leave prefill plans
    unwarmed. Each row selects among its causal window ``[0, n)``: the same
    exact selection.
    """
    offsets = torch.arange(
        1 - q_len_per_req, 1, device=seq_lens.device, dtype=torch.int32
    )
    row_ends = (seq_lens.unsqueeze(1) + offsets).reshape(-1).clamp_min(0)
    return gvr_prefill_topk(
        logits,
        torch.zeros_like(row_ends),
        row_ends,
        max_row_keys=max_seq_len,
        out=out,
    )


# A width past every plan GVR's prefill picks by row length: its power-of-two
# buckets stop at 32K, and BF16 rows strided past 64K take a 32-bit staging plan.
# Decode warms the prefill plans with the same width, so a role that also
# prefills compiles them once.
_GVR_PREFILL_WARMUP_COLUMNS = 1 << 20


def warmup_gvr_prefill_topk(
    topk: int, dtype: torch.dtype, device: torch.device, *, pdl: bool
) -> None:
    """Warm the prefill and decode fallback plans for this K, score dtype and PDL mode.

    Args:
        topk: Number of selected elements per row.
        dtype: Logits score dtype (``torch.float32`` or ``torch.bfloat16``).
        device: Target CUDA device on which to allocate the workspace and compile.
        pdl: Whether to compile plans with Programmatic Dependent Launch enabled.

    Returns:
        None.
    """
    with torch.cuda.device(device):
        gvr_workspace(device)
        _gvr_host.warmup_prefill(
            topk, _GVR_PREFILL_WARMUP_COLUMNS, dtype=dtype, pdl=pdl
        )


def gvr_prefill_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    max_row_keys: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Exact top-k of each prefill row's candidate range with the self-sampling GVR.

    Each row's selected values are exact; among keys tied at the threshold any
    may be selected. Under kernel warmup the call first compiles every prefill
    plan GVR can pick: the plan follows the row count's tier and a power-of-two
    bucket of ``max_row_keys``, so later prefills do not compile.

    Args:
        logits: FP32 or BF16 ``[rows, columns]`` scores with unit column
            stride, a row stride divisible by 4 (FP32) or 8 (BF16) and a
            16-byte aligned base.
        row_starts: Contiguous int32 ``[rows]`` first candidate column.
        row_ends: Contiguous int32 ``[rows]`` end (exclusive) of the
            candidates, at most ``logits``' row stride.
        max_row_keys: The most candidates of any row; it picks the launch plan.
        out: Contiguous, 16-byte aligned int32 ``[rows, topk]`` output.

    Returns:
        ``out``: each row's selected columns relative to its ``row_starts`` in no
        particular order; a row of at most ``topk`` candidates gets
        ``0 .. n - 1`` and then ``-1``.

    Raises:
        RuntimeError: Under CUDA graph capture, when no eager call has
            allocated the device's workspace; run one eager call (kernel
            warmup) before capture.
    """
    workspace = gvr_workspace(logits.device)
    pdl = pdl_enabled()
    if is_warming_up():
        warmup_gvr_prefill_topk(out.shape[1], logits.dtype, logits.device, pdl=pdl)
    _gvr_host.run_prefill(
        logits,
        row_starts,
        row_ends,
        out,
        max_row_len=max_row_keys,
        pdl=pdl,
        workspace=workspace,
    )
    return out


# Fused decode top-k: paged FP32 logits and the exact top-k in two launches.

_fused_indexer = None
if _ts_supported_arch():
    try:
        from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.dsa import (
            indexer as _fused_indexer,
        )
    except ImportError:
        _fused_indexer = None

# Requests one fused decode round schedules (the scorer's tile prefix sum), 0 without it.
FUSED_DECODE_TOPK_MAX_REQUESTS = (
    0 if _fused_indexer is None else _fused_indexer.MAX_REQUESTS
)

# Index-K page: 64 keys of 128 FP8 bytes, then their 64 FP32 scales.
_FUSED_PAGE = 64
_FUSED_ROW_BYTES = 128 + 4
_FUSED_HEADS = 32
_FUSED_TILE = 128


def _fused_outputs(
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
    *,
    tokens: int,
    topk: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The caller's slot rows and counts, or new ones.

    The slot rows are int32 ``[tokens, topk]`` with unit column stride and the
    counts int32 ``[tokens]``.
    """
    if out is None:
        out = torch.empty((tokens, topk), dtype=torch.int32, device=device)
    elif (
        out.shape != (tokens, topk)
        or out.dtype != torch.int32
        or out.device != device
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be int32 [{tokens}, {topk}] with unit column stride on "
            f"{device}, got {tuple(out.shape)} {out.dtype} {out.device} "
            f"strides {out.stride()}"
        )
    if lens_out is None:
        lens_out = torch.empty((tokens,), dtype=torch.int32, device=device)
    elif (
        lens_out.shape != (tokens,)
        or lens_out.dtype != torch.int32
        or lens_out.device != device
        or lens_out.stride(0) != 1
    ):
        raise ValueError(
            f"lens_out must be contiguous int32 [{tokens}] on {device}, got "
            f"{tuple(lens_out.shape)} {lens_out.dtype} {lens_out.device}"
        )
    return out, lens_out


def fused_decode_topk_scores(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    q_len_per_req: int,
    topk: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score and select a decode step with the fused CuTe DSL kernels.

    Args:
        q_fp8: ``[tokens, 32, 128]`` contiguous E4M3 index queries.
        weights: ``[tokens, 32]`` contiguous FP32 head weights with the query
            scales and the score scale folded in (``quantize_index_query_weights``).
        seq_lens: int32 ``[requests]`` request lengths, unit stride
            (``requests = tokens / q_len_per_req``).
        block_table: int32 ``[requests, pages]`` page table, unit column stride.
        index_k_cache: contiguous packed uint8 index-K plane ``[slots, 132]``.
        q_len_per_req: Query rows per request (1-8).
        topk: Keys selected per row.
        out: int32 ``[tokens, topk]`` slot rows, unit column stride; written.
        lens_out: int32 ``[tokens]`` counts; written.

    Returns:
        ``(logits, tops)``: the request-compact FP32 logits scratch and its
        int32 8-key maxima (indexer.py describes the layout). Rows of requests
        no longer than ``topk`` are not scored.
    """
    tokens = q_fp8.shape[0]
    device = q_fp8.device
    width = block_table.shape[1]
    # Request-compact rows: at most every row the whole block table's keys.
    row_capacity = -(-width * _FUSED_PAGE // _FUSED_TILE) * _FUSED_TILE
    elements = tokens * row_capacity
    # The scratch's size is a 32-bit runtime extent; offsets into it are 64-bit.
    if elements >= 1 << 31:
        raise ValueError(
            f"fused DSA decode top-k scratch of {elements} logits exceeds 2**31 "
            f"(tokens={tokens}, block-table width={width})"
        )
    logits = torch.empty(elements, dtype=torch.float32, device=device)
    tops = torch.empty(elements // 8, dtype=torch.int32, device=device)
    score, select = _fused_indexer.compile_indexer(
        int(q_len_per_req), int(topk), current_platform().sm_count, pdl_enabled()
    )
    score(
        q_fp8.view(torch.uint8).view(tokens * _FUSED_HEADS, 128),
        weights.view(-1),
        index_k_cache,
        block_table,
        seq_lens,
        seq_lens,  # row ends: the decode window's, from the request length
        seq_lens,  # global ends: read under KVP only
        logits,
        tops,
    )
    select(logits, tops, seq_lens, block_table, out, lens_out)
    return logits, tops


if _fused_indexer is not None:

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="cute_dsl_dsa_decode_topk",
        solution="cute_dsl",
        # Row-local and deterministic: ties go to the lowest key.
        features=frozenset({"batch_invariant"}),
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(weights_dtype),
                )
                for weights_dtype in (torch.float32, torch.bfloat16)
            }
            | {
                # Queries quantized ahead: unit scales, folded into the weights.
                format_signature(
                    q=dense_tensor_format(torch.float8_e4m3fn),
                    weights=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "logits_dtype": frozenset({torch.float32}),
            "q_len": frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
            "index_heads": frozenset({_FUSED_HEADS}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({_FUSED_PAGE}),
            "topk": frozenset({2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed"}),
            "slot_order": frozenset({"selection", "sorted"}),
        },
        # Opt-in: below every other leaf, so only solution="cute_dsl" selects it.
        priority=Priority.PORTABLE - 1,
    )
    def cute_dsl_dsa_decode_topk(
        q: torch.Tensor,
        weights: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        *,
        logits_dtype: torch.dtype,
        page_size: int,
        topk: int,
        softmax_scale: float,
        q_len_per_req: int,
        slot_order: str,
        index_k_cache: torch.Tensor | None,
        seq_lens_2d: torch.Tensor | None,
        plan: object | None,
        out: torch.Tensor | None = None,
        lens_out: torch.Tensor | None = None,
        batch_invariant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused DSA decode top-k: the paged logits and each row's exact top-k.

        The FP32 logits are bit-identical to DeepGEMM's paged MQA logits, with
        NaN and +inf scored -inf. The exact top-k of each row's causal window
        comes in ascending position order (ties at the threshold to the lowest
        positions), as global slots with a ``-1`` tail.

        Args:
            q: ``[tokens, 32, 128]`` BF16 index queries, unit last stride, or
                contiguous E4M3 ones with unit scales
                (``index_k_layernorm_fp8_scatter_and_quantize_query``).
            weights: ``[tokens, 32]`` FP32 or BF16 head weights, unit last
                stride; with E4M3 queries contiguous FP32 weights carrying
                each query's scale and the score scale.
            seq_lens: int32 ``[requests]`` request lengths; verify row ``j``
                sees ``seq_lens[req] - (q_len_per_req - 1) + j`` keys.
            block_table: int32 ``[requests, pages]`` page table of the index-K
                plane and the latent cache, unit column stride.
            page_size: Keys per page (64).
            topk: Keys selected per row (2048).
            softmax_scale: Score scale folded into the head weights; 1 with
                E4M3 queries, whose weights carry it.
            q_len_per_req: Query rows per request (1-8).
            slot_order: ``"selection"`` or ``"sorted"``; both emit ascending
                positions, which is this leaf's selection order.
            index_k_cache: Contiguous packed uint8 index-K plane ``[slots, 132]``.
            seq_lens_2d: The DeepGEMM scoring extent of other leaves; unused, the
                scorer schedules from ``seq_lens`` on the device.
            plan: The DeepGEMM schedule of other leaves; unused, as above.
            out: Optional int32 ``[tokens, topk]`` slots, unit column stride.
            lens_out: Optional contiguous int32 ``[tokens]`` counts.
            batch_invariant: Accepted for the facade; every selection is
                already a function of its own row.

        Returns:
            ``(slots, lens)``: ``[tokens, topk]`` global slots, ``-1`` past
            each row's count, and the counts ``min(window, topk)``.
        """
        del seq_lens_2d, plan, batch_invariant
        if slot_order not in SLOT_ORDERS:
            raise ValueError(
                f"slot_order must be one of {list(SLOT_ORDERS)}, got {slot_order!r}"
            )
        tokens = q.shape[0]
        q_len_per_req = int(q_len_per_req)
        if not 1 <= q_len_per_req <= 8 or tokens % q_len_per_req:
            raise ValueError(
                f"q_len_per_req={q_len_per_req} must be 1-8 and divide tokens={tokens}"
            )
        requests = tokens // q_len_per_req
        if requests > FUSED_DECODE_TOPK_MAX_REQUESTS:
            raise ValueError(
                f"the fused DSA decode top-k schedules at most "
                f"{FUSED_DECODE_TOPK_MAX_REQUESTS} requests, got {requests}"
            )
        if int(page_size) != _FUSED_PAGE or q.shape[1:] != (_FUSED_HEADS, 128):
            raise ValueError(
                "the fused DSA decode top-k takes [tokens, 32, 128] queries over "
                f"64-key pages, got {tuple(q.shape)} and page_size={page_size}"
            )
        if (
            index_k_cache is None
            or index_k_cache.dtype != torch.uint8
            or index_k_cache.dim() != 2
            or index_k_cache.shape[1] != _FUSED_ROW_BYTES
            or index_k_cache.shape[0] % _FUSED_PAGE
            or not index_k_cache.is_contiguous()
            or index_k_cache.data_ptr() % 16
        ):
            raise ValueError(
                "the fused DSA decode top-k reads a contiguous, 16-byte aligned "
                "packed uint8 index-K plane [slots, 132] of whole pages"
            )
        if (
            seq_lens.dtype != torch.int32
            or seq_lens.dim() != 1
            or seq_lens.shape[0] < requests
            or seq_lens.stride(0) != 1
        ):
            raise ValueError(
                f"seq_lens must be int32 with unit stride and {requests} entries"
            )
        if (
            block_table.dtype != torch.int32
            or block_table.dim() != 2
            or block_table.shape[0] < requests
            or block_table.shape[1] < 1
            or block_table.stride(1) != 1
        ):
            raise ValueError(
                "block_table must be int32 [requests, pages] with unit column stride"
            )
        prequantized = q.dtype == torch.float8_e4m3fn
        if prequantized and (
            softmax_scale != 1.0
            or weights.dtype != torch.float32
            or weights.shape != (tokens, _FUSED_HEADS)
            or not (q.is_contiguous() and weights.is_contiguous())
        ):
            raise ValueError(
                "E4M3 queries take unit scales: contiguous FP32 [tokens, 32] "
                "weights carrying the query scales and the score scale, and "
                f"softmax_scale 1, got softmax_scale={softmax_scale} and "
                f"{weights.dtype} weights {tuple(weights.shape)}"
            )
        out, lens_out = _fused_outputs(
            out, lens_out, tokens=tokens, topk=int(topk), device=q.device
        )
        if tokens == 0:
            return out, lens_out
        if prequantized:
            q_fp8, folded = q, weights
        else:
            q_fp8, folded = quantize_index_query_weights(q, weights, softmax_scale)
        fused_decode_topk_scores(
            q_fp8,
            folded,
            seq_lens[:requests],
            block_table[:requests],
            index_k_cache,
            q_len_per_req=q_len_per_req,
            topk=int(topk),
            out=out,
            lens_out=lens_out,
        )
        return out, lens_out


# Fused decode front: a decode round's q_a / kv_a RMSNorm, the stacked [q_b; wq_b]
# projection, the index query quantization and the index-K write in one launch.

_decode_front = None
if _ts_supported_arch():
    try:
        from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.dsa import (
            front as _decode_front,
        )
    except ImportError:
        _decode_front = None

# Rows one fused decode front serves, 0 without it.
DECODE_FRONT_MAX_ROWS = 0 if _decode_front is None else _decode_front.MAX_ROWS
_FRONT_Q_LORA = 1536
_FRONT_LATENT = 512
_FRONT_WQ_B_ROWS = _FUSED_HEADS * 128
_FRONT_MXFP4_ROW_BYTES = 68
# quantize_index_query_weights' amax floor: 1e-10 rounded to the BF16 query dtype.
_FRONT_AMAX_FLOOR = float(torch.tensor(1e-10, dtype=torch.bfloat16))
_FRONT_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


def decode_front_rows_supported(
    q_a: torch.Tensor,
    kv_a: torch.Tensor,
    index_key: torch.Tensor,
    head_weights: torch.Tensor,
) -> bool:
    """Whether ``cute_dsl_dsa_decode_front`` addresses these rows.

    Args:
        q_a: ``[rows, 1536]`` q latent rows.
        kv_a: ``[rows, 512]`` latent rows (normalized in place).
        index_key: ``[rows, 128]`` pre-norm index keys.
        head_weights: ``[rows, 32]`` index head weights.

    Returns:
        True for 1 to ``DECODE_FRONT_MAX_ROWS`` CUDA BF16 rows with unit inner
        stride, 16-byte aligned q_a and kv_a rows and 8-byte aligned key rows
        (columns of the K3 decode chain's packed projection qualify).
    """
    rows = q_a.shape[0]
    widths = (_FRONT_Q_LORA, _FRONT_LATENT, 128, _FUSED_HEADS)
    tensors = (q_a, kv_a, index_key, head_weights)
    return (
        1 <= rows <= DECODE_FRONT_MAX_ROWS
        and all(
            t.dim() == 2
            and t.shape == (rows, width)
            and t.dtype == torch.bfloat16
            and t.is_cuda
            and t.stride(1) == 1
            for t, width in zip(tensors, widths)
        )
        and all(t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0 for t in tensors[:2])
        and index_key.stride(0) % 4 == 0
        and index_key.data_ptr() % 8 == 0
    )


if _decode_front is not None:

    @register_kernel(
        "attention",
        "dsa_decode_front",
        name="cute_dsl_dsa_decode_front",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q_a=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        traits={
            "q_lora_rank": frozenset({_FRONT_Q_LORA}),
            "kv_lora_rank": frozenset({_FRONT_LATENT}),
            "q_b_rows": frozenset({2304}),
            "index_heads": frozenset({_FUSED_HEADS}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({_FUSED_PAGE}),
            "index_k_format": frozenset({"fp8_scaled", "mxfp4"}),
            "index_k_layout": frozenset({"packed"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_dsa_decode_front(
        q_a: torch.Tensor,
        kv_a: torch.Tensor,
        index_key: torch.Tensor,
        head_weights: torch.Tensor,
        *,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        norm_eps: float,
        query_weight: torch.Tensor,
        q_b_rows: int,
        key_norm_weight: torch.Tensor,
        key_norm_bias: torch.Tensor,
        key_norm_eps: float,
        index_k_cache: torch.Tensor,
        slots: torch.Tensor,
        slot_owner: tuple[int, int, int, int] | None,
        page_size: int,
        softmax_scale: float,
        index_k_format: str = "fp8_scaled",
        weights_dtype: torch.dtype = torch.float32,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor
    ]:
        """A decode round's attention front, one cluster launch.

        It produces, bit for bit unless noted:

        - ``q_norm``: ``rmsnorm_fused_parallel``'s normalized ``q_a``, and
          ``kv_a`` normalized in place, both with ``norm_eps``;
        - ``projected = q_norm @ query_weight.T`` in FP32, rounded to BF16
          (the K accumulation order differs from a GEMM library's, so a
          value may differ from it by one BF16 step);
        - for ``fp8_scaled``: ``quantize_index_query_weights(projected[:,
          q_b_rows:], head_weights, softmax_scale)`` and
          ``index_k_layernorm_fp8_scatter(...)``'s plane bytes;
        - for ``mxfp4``: ``dsa_quantize_index_query_mxfp4(projected[:,
          q_b_rows:], query_weights=head_weights, weights_out=...,
          softmax_scale=softmax_scale)`` and
          ``index_k_layernorm_scatter_and_pack_query(...)``'s mxfp4 plane bytes.

        Args:
            q_a: ``[rows, 1536]`` BF16 q latent rows (``decode_front_rows_supported``).
            kv_a: ``[rows, 512]`` BF16 latent rows, normalized in place.
            index_key: ``[rows, 128]`` BF16 pre-norm index keys.
            head_weights: ``[rows, 32]`` BF16 index head weights.
            q_norm_weight: ``[1536]`` BF16 q_a RMSNorm weight.
            kv_norm_weight: ``[512]`` BF16 kv_a RMSNorm weight.
            norm_eps: The RMSNorm epsilon of both (``rmsnorm_fused_parallel``
                takes one).
            query_weight: Contiguous ``[q_b_rows + 4096, 1536]`` BF16 stacked
                [q_b; wq_b] weight, 16-byte aligned.
            q_b_rows: The q_b rows ahead of the index query rows (2304).
            key_norm_weight: ``[128]`` FP32 or BF16 index-key LayerNorm weight.
            key_norm_bias: ``[128]`` index-key LayerNorm bias, same dtype.
            key_norm_eps: The index-key LayerNorm epsilon.
            index_k_cache: Contiguous packed uint8 plane ``[slots, 132]``
                (``fp8_scaled``) or ``[slots, 68]`` (``mxfp4``) of whole pages,
                16-byte aligned.
            slots: Contiguous int64 or int32 ``[rows]`` non-negative plane
                slots, or virtual slots under ``slot_owner``.
            slot_owner: None, or ``virtual_slots_to_local``'s ``(rows_per_page,
                virtual_block_count, degree, rank)`` of a KVP placement over
                two or more ranks: only this rank's rows are written, at their
                local plane slots.
            page_size: Slots per plane page (64).
            softmax_scale: Score scale folded into the head weights.
            index_k_format: ``"fp8_scaled"`` or ``"mxfp4"``.
            weights_dtype: Output dtype of the folded head weights (``float32``
                for ``fp8_scaled``; ``float32`` or ``bfloat16`` for ``mxfp4``).

        Returns:
            ``(q_norm, projected, q_quant, q_scales, weights)``: ``[rows,
            1536]`` BF16, ``[rows, q_b_rows + 4096]`` BF16 (the q_b rows, then
            the BF16 index query), the quantized index queries (``[rows, 32,
            128]`` E4M3 for ``fp8_scaled`` or ``[rows, 32, 64]`` uint8 E2M1
            codes for ``mxfp4``), ``None`` (``fp8_scaled``) or ``[rows, 32]``
            int32 UE8M0 scale words (``mxfp4``), and ``[rows, 32]`` contiguous
            folded head weights in ``weights_dtype``.
        """
        if index_k_format not in ("fp8_scaled", "mxfp4"):
            raise ValueError(
                "index_k_format must be 'fp8_scaled' or 'mxfp4', got "
                f"{index_k_format!r}"
            )
        mxfp4 = index_k_format == "mxfp4"
        if mxfp4:
            if weights_dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    f"mxfp4 weights_dtype must be float32 or bfloat16, got {weights_dtype}"
                )
        elif weights_dtype != torch.float32:
            raise ValueError(
                f"fp8_scaled weights_dtype must be float32, got {weights_dtype}"
            )
        expected_row_bytes = _FRONT_MXFP4_ROW_BYTES if mxfp4 else _FUSED_ROW_BYTES
        if not decode_front_rows_supported(q_a, kv_a, index_key, head_weights):
            raise ValueError(
                "the fused decode front takes 1-"
                f"{DECODE_FRONT_MAX_ROWS} BF16 rows q_a [rows, 1536], kv_a [rows, "
                "512] (16-byte aligned rows), keys [rows, 128] (8-byte aligned) "
                "and head weights [rows, 32] with unit inner stride, got "
                f"{[(tuple(t.shape), t.stride(), t.dtype) for t in (q_a, kv_a, index_key, head_weights)]}"
            )
        rows, device = q_a.shape[0], q_a.device
        width = q_b_rows + _FRONT_WQ_B_ROWS
        norm_dtype = key_norm_weight.dtype
        if (
            query_weight.shape != (width, _FRONT_Q_LORA)
            or query_weight.dtype != torch.bfloat16
            or not query_weight.is_contiguous()
            or query_weight.data_ptr() % 16
        ):
            raise ValueError(
                f"query_weight must be a contiguous 16-byte aligned BF16 [{width}, "
                f"{_FRONT_Q_LORA}] [q_b; wq_b], got {tuple(query_weight.shape)} "
                f"{query_weight.dtype}"
            )
        for name, tensor, size in (
            ("q_norm_weight", q_norm_weight, _FRONT_Q_LORA),
            ("kv_norm_weight", kv_norm_weight, _FRONT_LATENT),
        ):
            if (
                tensor.shape != (size,)
                or tensor.dtype != torch.bfloat16
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 16
            ):
                raise ValueError(f"{name} must be a contiguous BF16 [{size}]")
        if (
            norm_dtype not in (torch.float32, torch.bfloat16)
            or key_norm_bias.dtype != norm_dtype
            or key_norm_weight.shape != (128,)
            or key_norm_bias.shape != (128,)
            or not (key_norm_weight.is_contiguous() and key_norm_bias.is_contiguous())
            or key_norm_weight.data_ptr() % 16
            or key_norm_bias.data_ptr() % 16
        ):
            raise ValueError(
                "the index-key LayerNorm weight and bias must be contiguous [128] "
                "FP32 or BF16 of one dtype"
            )
        if (
            int(page_size) != _FUSED_PAGE
            or index_k_cache.dtype != torch.uint8
            or index_k_cache.dim() != 2
            or index_k_cache.shape[1] != expected_row_bytes
            or index_k_cache.shape[0] % _FUSED_PAGE
            or not index_k_cache.is_contiguous()
            or index_k_cache.data_ptr() % 16
        ):
            raise ValueError(
                "the fused decode front writes a contiguous, 16-byte aligned packed "
                f"uint8 index-K plane [slots, {expected_row_bytes}] of whole "
                f"{_FUSED_PAGE}-slot pages"
            )
        if (
            slots.shape != (rows,)
            or slots.dtype not in (torch.int64, torch.int32)
            or slots.stride(0) != 1
        ):
            raise ValueError(f"slots must be contiguous int64 or int32 [{rows}]")
        # One owner writes every row at its slot.
        rows_per_page, virtual_blocks, degree, rank = _FUSED_PAGE, 1, 1, 0
        if slot_owner is not None:
            rows_per_page, virtual_blocks, degree, rank = (int(v) for v in slot_owner)
            if (
                rows_per_page <= 0
                or rows_per_page % _FUSED_PAGE
                or virtual_blocks < 2
                or degree < 2
                or not 0 <= rank < degree
                or rows_per_page * virtual_blocks >= 2**31
            ):
                raise ValueError(
                    "slot_owner must be (rows_per_page, virtual_block_count, "
                    f"degree, rank) of whole {_FUSED_PAGE}-slot pages over two "
                    f"or more ranks, got {slot_owner}"
                )
        q_norm = torch.empty((rows, _FRONT_Q_LORA), dtype=torch.bfloat16, device=device)
        projected = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
        weights = torch.empty((rows, _FUSED_HEADS), dtype=weights_dtype, device=device)
        if mxfp4:
            q_quant = torch.empty(
                (rows, _FUSED_HEADS, 64), dtype=torch.uint8, device=device
            )
            q_scales: torch.Tensor | None = torch.empty(
                (rows, _FUSED_HEADS), dtype=torch.int32, device=device
            )
            q_flat = q_quant.view(rows, _FUSED_HEADS * 64)
            scales_arg = q_scales
        else:
            q_quant = torch.empty(
                (rows, _FUSED_HEADS, 128), dtype=torch.float8_e4m3fn, device=device
            )
            q_scales = None
            q_flat = q_quant.view(torch.uint8).view(rows, _FRONT_WQ_B_ROWS)
            # Unused in FP8's compiled kernel; pass ``weights`` to satisfy the slot's type.
            scales_arg = weights
        front = _decode_front.compile_front(
            -(-rows // 16),
            int(q_b_rows),
            slots.dtype == torch.int64,
            norm_dtype == torch.float32,
            pdl_enabled(),
            mxfp4=mxfp4,
            weights_bf16=weights_dtype == torch.bfloat16,
        )
        front(
            q_a,
            kv_a,
            index_key,
            head_weights,
            q_norm_weight,
            kv_norm_weight,
            query_weight,
            key_norm_weight,
            key_norm_bias,
            index_k_cache,
            slots,
            q_norm,
            projected,
            q_flat,
            scales_arg,
            weights,
            _FRONT_Q_LORA,
            _FRONT_LATENT,
            float(norm_eps),
            float(key_norm_eps),
            _FRONT_FP8_MAX,
            _FRONT_AMAX_FLOOR,
            float(softmax_scale),
            rows_per_page,
            virtual_blocks,
            degree,
            rank,
        )
        return q_norm, projected, q_quant, q_scales, weights


# Owned selection: a KVP rank's share of the merged top-k in one launch.

if _fused_indexer is not None:
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection import (
        cute_dsl_select_owned_from_gathered,
        owned_selection_supported,
    )

    @register_kernel(
        "attention",
        "dsa_select_owned_candidates",
        name="cute_dsl_dsa_select_owned_candidates",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            format_signature(scores=dense_tensor_format(dtype))
            for dtype in (torch.float32, torch.bfloat16)
        ),
        traits={
            "topk": frozenset({512, 1024, 2048}),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        owned_selection_supported,
                        "ranks",
                        "rows",
                        "topk",
                        "rank_stride",
                    )
                }
            ),
        },
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_dsa_select_owned_candidates(
        scores: torch.Tensor,
        positions: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        *,
        rank: int,
        topk: int,
        page_size: int,
        out: torch.Tensor | None = None,
        lens_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``dsa_select_owned_candidates`` in one launch.

        Serves the sizes ``dsa_select_owned_candidates_supported`` admits.

        Args:
            scores: BF16 or FP32 ``[ranks, rows, topk]`` every rank's gathered
                candidate scores (``-inf`` invalid), rows contiguous; the rank
                stride may be wider.
            positions: Int32 ``[rows, topk]`` logical positions of this
                rank's candidates, rows contiguous.
            local_page_table: Int32 ``[requests, pages]`` this rank's local
                pages (``-1`` where not owned), rows contiguous.
            query_requests: Int32 ``[rows]`` request of every row.
            rank: This rank's index in ``scores``.
            topk: Entries selected per row over all ranks.
            page_size: Tokens per page of ``local_page_table``.
            out: Optional contiguous int32 ``[rows, topk]`` output.
            lens_out: Optional contiguous int32 ``[rows]`` output.

        Returns:
            ``(out, lens_out)``: this rank's kept candidates as local slots
            in candidate order, ``-1`` after, and their count per row.
        """
        degree, rows, width = scores.shape
        if (
            width != topk
            or scores.stride()[1:] != (width, 1)
            or not owned_selection_supported(
                ranks=degree, rows=rows, topk=topk, rank_stride=scores.stride(0)
            )
        ):
            raise ValueError(
                "owned selection needs BF16 or FP32 [ranks, rows, topk] scores with "
                "contiguous rows, power-of-two ranks and topk, and every rank's "
                f"row in registers; got {tuple(scores.shape)} strided "
                f"{scores.stride()} for top-{topk}"
            )
        if not 0 <= rank < degree:
            raise ValueError(f"rank {rank} is outside {degree} ranks")
        if any(
            value.dtype != torch.int32
            for value in (positions, local_page_table, query_requests)
        ):
            raise TypeError(
                "candidate positions, local pages, and requests must be int32"
            )
        if positions.shape != (rows, width) or positions.stride(1) != 1:
            raise ValueError(
                "this rank's candidate positions need contiguous [rows, topk] rows"
            )
        if local_page_table.stride(1) != 1:
            raise ValueError("local pages need contiguous rows")
        if query_requests.shape != (rows,) or not query_requests.is_contiguous():
            raise ValueError("every row needs its request")
        if out is None:
            out = torch.empty((rows, topk), device=scores.device, dtype=torch.int32)
        if lens_out is None:
            lens_out = torch.empty((rows,), device=scores.device, dtype=torch.int32)
        if out.shape != (rows, topk) or not out.is_contiguous():
            raise ValueError("owned slots need a contiguous [rows, topk] output")
        if lens_out.shape != (rows,) or not lens_out.is_contiguous():
            raise ValueError("owned counts need a contiguous [rows] output")
        return cute_dsl_select_owned_from_gathered(
            scores,
            positions,
            local_page_table,
            query_requests,
            rank=rank,
            topk=topk,
            page_size=page_size,
            out=out,
            lens_out=lens_out,
        )


# Owned selection from every rank's best scores: the same share, fewer bytes gathered.

if _fused_indexer is not None:
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_topm import (
        cute_dsl_select_owned_topm,
        cute_dsl_send_owned_topm,
        owned_topm_supported,
    )

    _OWNED_TOPM_CAPABILITY = CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
        vendors=frozenset({"nvidia"}),
    )
    _OWNED_TOPM_TRAITS = {
        "problem_filter": frozenset(
            {traits_problem_filter(owned_topm_supported, "ranks", "topk", "sent")}
        ),
    }

    @register_kernel(
        "attention",
        "dsa_send_owned_topm",
        name="cute_dsl_dsa_send_owned_topm",
        solution="cute_dsl",
        capability=_OWNED_TOPM_CAPABILITY,
        signatures=frozenset(
            {format_signature(scores=dense_tensor_format(torch.float32))}
        ),
        traits=_OWNED_TOPM_TRAITS,
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_dsa_send_owned_topm(
        scores: torch.Tensor, *, out: torch.Tensor
    ) -> torch.Tensor:
        """Run ``dsa_send_owned_topm`` in one launch, one CTA per row.

        Args:
            scores: FP32 ``[rows, topk]`` candidate scores, rows contiguous.
            out: FP32 ``[rows, sent]`` output, rows contiguous.

        Returns:
            ``out``: each row's best live scores, ``-inf`` after.
        """
        if (
            scores.dtype != torch.float32
            or out.dtype != torch.float32
            or scores.dim() != 2
            or out.shape[0] != scores.shape[0]
            or scores.stride(1) != 1
            or out.stride(1) != 1
            or scores.data_ptr() % 16
            or out.data_ptr() % 16
        ):
            raise ValueError(
                "the best-scores pass needs FP32 [rows, topk] scores and a "
                f"[rows, sent] output with 16-byte aligned contiguous rows; got "
                f"{tuple(scores.shape)} and {tuple(out.shape)}"
            )
        return cute_dsl_send_owned_topm(scores, out)

    @register_kernel(
        "attention",
        "dsa_select_owned_topm",
        name="cute_dsl_dsa_select_owned_topm",
        solution="cute_dsl",
        capability=_OWNED_TOPM_CAPABILITY,
        signatures=frozenset(
            {format_signature(scores=dense_tensor_format(torch.float32))}
        ),
        traits=_OWNED_TOPM_TRAITS,
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_dsa_select_owned_topm(
        gathered: torch.Tensor,
        peers: torch.Tensor,
        positions: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        *,
        rank: int,
        topk: int,
        page_size: int,
        out: torch.Tensor,
        lens_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``dsa_select_owned_topm`` in one launch, one CTA per row.

        Args:
            gathered: FP32 ``[ranks, rows, sent]`` every rank's best scores,
                rows contiguous; the rank stride may be wider.
            peers: Int64 ``[ranks]`` addresses of every rank's FP32
                ``[rows, topk]`` scores.
            positions: Int32 ``[rows, topk]`` this rank's candidate positions.
            local_page_table: Int32 ``[requests, pages]`` this rank's pages.
            query_requests: Int32 ``[rows]`` request of every row.
            rank: This rank's index in ``gathered``.
            topk: Entries selected per row over all ranks.
            page_size: Tokens per page of ``local_page_table``.
            out: Contiguous int32 ``[rows, topk]`` output.
            lens_out: Contiguous int32 ``[rows]`` output.

        Returns:
            ``(out, lens_out)``: this rank's kept candidates as local slots in
            candidate order, ``-1`` after, and their count per row.
        """
        degree, rows, sent = gathered.shape
        if gathered.dtype != torch.float32 or gathered.stride()[1:] != (sent, 1):
            raise ValueError(
                "the best-scores selection needs FP32 [ranks, rows, sent] "
                f"scores with contiguous rows; got {tuple(gathered.shape)} "
                f"strided {gathered.stride()}"
            )
        if not 0 <= rank < degree:
            raise ValueError(f"rank {rank} is outside {degree} ranks")
        if peers.dtype != torch.int64 or peers.shape != (degree,):
            raise ValueError("every rank needs the int64 address of its scores")
        if any(
            value.dtype != torch.int32
            for value in (positions, local_page_table, query_requests)
        ):
            raise TypeError(
                "candidate positions, local pages, and requests must be int32"
            )
        if positions.shape != (rows, topk) or positions.stride(1) != 1:
            raise ValueError(
                "this rank's candidate positions need contiguous [rows, topk] rows"
            )
        if local_page_table.stride(1) != 1:
            raise ValueError("local pages need contiguous rows")
        if query_requests.shape != (rows,) or not query_requests.is_contiguous():
            raise ValueError("every row needs its request")
        if out.shape != (rows, topk) or not out.is_contiguous():
            raise ValueError("owned slots need a contiguous [rows, topk] output")
        if lens_out.shape != (rows,) or not lens_out.is_contiguous():
            raise ValueError("owned counts need a contiguous [rows] output")
        return cute_dsl_select_owned_topm(
            gathered,
            peers,
            positions,
            local_page_table,
            query_requests,
            rank=rank,
            topk=topk,
            page_size=page_size,
            out=out,
            lens_out=lens_out,
        )


# KVP decode candidates: a rank's local index candidates in two launches.

if _fused_indexer is not None:
    from tokenspeed_kernel.ops.attention.dsa import DSAIndexCandidatePages

    @register_kernel(
        "attention",
        "dsa_decode_index_candidates",
        name="cute_dsl_dsa_decode_index_candidates",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset({format_signature(q=dense_tensor_format(torch.bfloat16))}),
        traits={
            # The scorer's tile prefix sum holds this many requests.
            "requests_max": frozenset({FUSED_DECODE_TOPK_MAX_REQUESTS}),
            "index_heads": frozenset({_FUSED_HEADS}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({_FUSED_PAGE}),
            "topk": frozenset({1024, 2048, 3072, 4096}),
            "query_group_size": frozenset(range(1, 9)),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_dsa_decode_index_candidates(
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        pages: DSAIndexCandidatePages,
        *,
        row_lengths: torch.Tensor,
        query_group_size: int,
        page_size: int,
        topk: int,
        softmax_scale: float,
        scores_out: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``dsa_decode_index_candidates`` in two launches.

        The KVP scorer writes every row's FP32 logits over the request's
        compact pages (its last row's, a prefix of which every earlier row
        sees) to each row's own end; the candidates select writes each row's
        exact local top-k as logical positions and the logits.

        Args:
            q: BF16 ``[rows, 32, 128]`` index queries, unit inner stride.
            weights: ``[rows, 32]`` head weights.
            index_k_cache: Contiguous packed ``fp8_scaled`` plane ``[slots,
                132]`` of whole 64-slot pages.
            pages: The rows' compact owned pages and local lengths.
            row_lengths: Int32 ``[rows]`` keys each row sees over every rank.
            query_group_size: Consecutive rows of one request (1-8).
            page_size: Tokens per plane page (64).
            topk: Candidates per row.
            softmax_scale: Score scale folded into the head weights.
            scores_out: Optional FP32 ``[rows, topk]`` storage with contiguous
                rows for the scores.

        Returns:
            ``(positions, scores)``: int32 and FP32 ``[rows, topk]``, ``-1``
            and ``-inf`` for invalid candidates.
        """
        rows, device = q.shape[0], q.device
        group = int(query_group_size)
        if (
            int(page_size) != _FUSED_PAGE
            or index_k_cache.dtype != torch.uint8
            or index_k_cache.dim() != 2
            or index_k_cache.shape[1] != _FUSED_ROW_BYTES
            or index_k_cache.shape[0] % _FUSED_PAGE
            or not index_k_cache.is_contiguous()
            or index_k_cache.data_ptr() % 16
        ):
            raise ValueError(
                "KVP decode candidates read a contiguous, 16-byte aligned packed "
                "uint8 index-K plane [slots, 132] of whole 64-slot pages"
            )
        if rows % group or pages.lengths.shape != (rows, 1):
            raise ValueError(
                f"{rows} decode rows need {group}-row request groups and their "
                "[rows, 1] local lengths"
            )
        if rows // group > FUSED_DECODE_TOPK_MAX_REQUESTS:
            raise ValueError(
                f"KVP decode candidates schedule at most "
                f"{FUSED_DECODE_TOPK_MAX_REQUESTS} requests, got {rows // group}"
            )
        if scores_out is not None and (
            scores_out.shape != (rows, topk)
            or scores_out.dtype != torch.float32
            or scores_out.stride(1) != 1
        ):
            raise ValueError(f"scores_out must be FP32 [{rows}, {topk}] rows")
        positions = torch.empty((rows, topk), dtype=torch.int32, device=device)
        scores = scores_out
        if scores is None:
            scores = torch.empty((rows, topk), dtype=torch.float32, device=device)
        if not rows:
            return positions, scores
        q_fp8, folded = quantize_index_query_weights(q, weights, softmax_scale)
        # Every request's compact pages, logical columns and length: its last
        # row's, a prefix of which every earlier row of it sees.
        row_ends = pages.lengths.view(-1)
        width = pages.pages.shape[1]
        row_capacity = -(-width * _FUSED_PAGE // _FUSED_TILE) * _FUSED_TILE
        elements = rows * row_capacity
        if elements >= 1 << 31:
            raise ValueError(
                f"KVP decode candidates scratch of {elements} logits exceeds "
                f"2**31 (rows={rows}, columns={width})"
            )
        logits = torch.empty(elements, dtype=torch.float32, device=device)
        tops = torch.empty(elements // 8, dtype=torch.int32, device=device)
        score, select = _fused_indexer.compile_candidates(
            group, int(topk), current_platform().sm_count, pdl_enabled()
        )
        score(
            q_fp8.view(torch.uint8).view(rows * _FUSED_HEADS, 128),
            folded.view(-1),
            index_k_cache,
            pages.pages[group - 1 :: group],
            row_ends[group - 1 :: group],
            row_ends,
            row_lengths,
            logits,
            tops,
        )
        select(
            logits,
            tops,
            row_ends[group - 1 :: group],
            row_ends,
            row_lengths,
            pages.positions[group - 1 :: group],
            positions,
            scores,
        )
        return positions, scores


_SPARSE_MQA_ARCHS = frozenset({ArchVersion(10, 0), ArchVersion(10, 3)})
if _ts_supported_arch() and current_platform().arch_version in _SPARSE_MQA_ARCHS:
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl.sparse_mqa import (
        launch_cute_dsl_sparse_mqa,
    )

    _SPARSE_MQA_CAPABILITY = CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 3),
        vendors=frozenset({"nvidia"}),
    )
    _SPARSE_MQA_SIGNATURES = frozenset(
        {format_signature(q=dense_tensor_format(torch.bfloat16))}
    )
    _SPARSE_MQA_COMMON_TRAITS = {
        "num_heads": frozenset(range(1, 33)),
        "head_dim": frozenset({256}),
        "qk_nope_head_dim": frozenset({256, 512}),
        "kv_lora_rank": frozenset({512}),
        "qk_rope_head_dim": frozenset({0}),
        "page_size": frozenset({64}),
        "topk": frozenset({512, 1024, 2048}),
        "has_kv_cache": frozenset({False, True}),
        "has_sparse_kv_cache": frozenset({False, True}),
        "topk_layout": frozenset({"global_slots"}),
        "logit_cap": frozenset({False}),
        "return_lse": frozenset({False, True}),
        "sparse_mqa": frozenset({True}),
    }

    @register_kernel(
        "attention",
        "dsa_decode",
        name="cute_dsl_dsa_sparse_mqa_decode",
        solution="cute_dsl",
        features={"sparse_mqa"},
        capability=_SPARSE_MQA_CAPABILITY,
        signatures=_SPARSE_MQA_SIGNATURES,
        traits={
            **_SPARSE_MQA_COMMON_TRAITS,
            "q_len": frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
        },
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_dsa_sparse_mqa_decode(
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        sparse_kv_cache: torch.Tensor | None,
        topk_slots: torch.Tensor,
        topk_lens: torch.Tensor | None,
        max_seqlen_k: int,
        qk_nope_head_dim: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        softmax_scale: float,
        page_size: int,
        q_len_per_req: int = 1,
        kv_seq_lens: torch.Tensor | None = None,
        logit_cap: float = 0.0,
        k_scale: float = 1.0,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
        enable_pdl: bool = False,
        *,
        sparse_mqa: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not sparse_mqa:
            raise ValueError("cute_dsl_dsa_sparse_mqa requires sparse_mqa=True")
        del (
            max_seqlen_k,
            qk_nope_head_dim,
            kv_lora_rank,
            qk_rope_head_dim,
            page_size,
            q_len_per_req,
            kv_seq_lens,
            logit_cap,
        )
        return launch_cute_dsl_sparse_mqa(
            q=q,
            kv_cache=kv_cache,
            sparse_kv_cache=sparse_kv_cache,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            softmax_scale=softmax_scale,
            k_scale=k_scale,
            return_lse=return_lse,
            out=out,
            enable_pdl=enable_pdl,
        )

    @register_kernel(
        "attention",
        "dsa_prefill",
        name="cute_dsl_dsa_sparse_mqa_prefill",
        solution="cute_dsl",
        features={"sparse_mqa"},
        capability=_SPARSE_MQA_CAPABILITY,
        signatures=_SPARSE_MQA_SIGNATURES,
        traits={
            **_SPARSE_MQA_COMMON_TRAITS,
            "q_len": frozenset({1}),
        },
        priority=Priority.SPECIALIZED,
    )
    def cute_dsl_dsa_sparse_mqa_prefill(
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        sparse_kv_cache: torch.Tensor | None,
        topk_slots: torch.Tensor,
        topk_lens: torch.Tensor | None,
        max_seqlen_k: int,
        qk_nope_head_dim: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        softmax_scale: float,
        page_size: int,
        q_len_per_req: int = 1,
        kv_seq_lens: torch.Tensor | None = None,
        logit_cap: float = 0.0,
        k_scale: float = 1.0,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
        enable_pdl: bool = False,
        *,
        sparse_mqa: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not sparse_mqa:
            raise ValueError("cute_dsl_dsa_sparse_mqa requires sparse_mqa=True")
        del (
            max_seqlen_k,
            qk_nope_head_dim,
            kv_lora_rank,
            qk_rope_head_dim,
            page_size,
            q_len_per_req,
            kv_seq_lens,
            logit_cap,
        )
        return launch_cute_dsl_sparse_mqa(
            q=q,
            kv_cache=kv_cache,
            sparse_kv_cache=sparse_kv_cache,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            softmax_scale=softmax_scale,
            k_scale=k_scale,
            return_lse=return_lse,
            out=out,
            enable_pdl=enable_pdl,
        )
