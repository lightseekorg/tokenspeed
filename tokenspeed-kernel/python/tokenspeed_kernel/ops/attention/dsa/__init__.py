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

import functools
import math
import os
from dataclasses import dataclass
from typing import Callable

import torch
from tokenspeed_kernel.ops.attention._signature import attention_format_signature
from tokenspeed_kernel.ops.attention.dsa._triton.candidate_exchange import (
    candidate_record_width,
)
from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
    compact_index_pages,
)
from tokenspeed_kernel.ops.attention.dsa._workspace import (
    current_dsa_prefill_workspaces,
    dsa_prefill_workspaces,
)
from tokenspeed_kernel.platform import (
    PlatformInfo,
    current_platform,
    pdl_enabled,
    resolve_enable_pdl,
)
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec
from tokenspeed_kernel.selection import (
    KernelPlan,
    NoKernelFoundError,
    SelectedKernel,
    resolve_kernel_override,
    select_kernel,
)
from tokenspeed_kernel.signature import (
    FormatSignature,
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    tensor_format,
)
from tokenspeed_kernel.traits import (
    CANDIDATE_LENS_CPU_FEATURE,
    FLASHINFER_TIE_ORDER_FEATURE,
    INDEX_K_WORKSPACE_ROWS_FEATURE,
    ROW_STARTS_CPU_FEATURE,
    SLOT_ORDERS,
)

AttentionResult = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]


_THROWAWAY_CAPTURE_DIR = os.environ.get("TOKENSPEED_THROWAWAY_TOPK_CAPTURE_DIR")


@dataclass(frozen=True)
class DSAResources:
    """Provider-owned communication window, buffer views and matching release."""

    window: object
    outputs: dict
    release: Callable


def prepare_dsa_resources(*, group, rank, heads):
    """Select and allocate DSA communication resources outside graph capture."""
    return select_kernel("attention", "dsa_prepare_resources", format_signature())(
        group=group, rank=rank, heads=heads
    )


# An mxfp4 index query: uint8 [tokens, heads, head_dim / 2] E2M1 codes (even
# element in the low nibble) and, per (token, head), head_dim / 32 UE8M0
# scales as the bytes of one int32 word -- the mxfp4 index-K row codec.
MXFP4_INDEX_QUERY_FORMAT = tensor_format(
    "mxfp4",
    torch.uint8,
    scale=ScaleFormat(
        storage_dtype=torch.uint8, granularity="block", block_shape=(32,)
    ),
)


def _index_query_format(dtype: torch.dtype):
    """A uint8 index query holds packed MXFP4 codes."""
    if dtype == torch.uint8:
        return MXFP4_INDEX_QUERY_FORMAT
    return dense_tensor_format(dtype)


def _index_query_head_dim(q: torch.Tensor) -> int:
    """Elements per index-query head: an mxfp4 byte packs two."""
    return 2 * q.shape[-1] if q.dtype == torch.uint8 else q.shape[-1]


@functools.cache
def _index_query_signature(
    q_dtype: torch.dtype, weights_dtype: torch.dtype
) -> FormatSignature:
    return format_signature(
        q=_index_query_format(q_dtype), weights=dense_tensor_format(weights_dtype)
    )


def dsa_quantize_index_query_mxfp4(
    q: torch.Tensor,
    *,
    query_weights: torch.Tensor | None = None,
    weights_out: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 index queries ``[tokens, heads, 128]`` to mxfp4.

    Returns uint8 ``[tokens, heads, 64]`` codes and int32 ``[tokens, heads]``
    scale words (``MXFP4_INDEX_QUERY_FORMAT``), encoded per (token, head) by
    the codec of mxfp4 index-K rows, so queries round as the keys they meet.
    When ``query_weights``, ``weights_out`` and ``softmax_scale`` are
    given, the same launch folds ``query_weights * softmax_scale`` into
    ``weights_out``.
    """
    if q.ndim != 3 or q.shape[-1] != 128 or q.dtype != torch.bfloat16:
        raise ValueError("mxfp4 index queries quantize BF16 [tokens, heads, 128]")
    # Each CuTe load reads 16 adjacent BF16 values.
    aligned = (
        q.stride(2) == 1
        and q.stride(1) % 16 == 0
        and q.stride(0) % 16 == 0
        and q.data_ptr() % 32 == 0
    )
    kernel = select_kernel(
        "attention",
        "dsa_quantize_index_query_mxfp4",
        attention_format_signature(x=q),
        traits={
            "inputs_aligned": aligned,
            "weights_dtype": None if query_weights is None else query_weights.dtype,
        },
    )
    return kernel(
        q,
        query_weights=query_weights,
        weights_out=weights_out,
        softmax_scale=softmax_scale,
    )


def _selects(op: str, signature, traits: dict, solution: str | None) -> bool:
    """Whether attention ``op`` selects a kernel for ``traits``."""
    try:
        select_kernel("attention", op, signature, traits=traits, solution=solution)
    except NoKernelFoundError:
        return False
    return True


def dsa_interleave_rope(
    tensor: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    rope_dim: int,
) -> torch.Tensor:
    """Apply the indexer's interleaved RoPE through its selected device kernel."""
    kernel = select_kernel(
        "attention",
        "dsa_interleave_rope",
        attention_format_signature(tensor=tensor),
        traits={"rope_dim": int(rope_dim)},
    )
    return kernel(
        tensor=tensor,
        positions=positions,
        cos_sin_cache=cos_sin_cache,
        rope_dim=rope_dim,
    )


LSE_LN = math.log2(math.e)

# The order a token's selected KV rows are reduced in: established by the
# top-k leaf (``dsa_decode_topk`` / ``dsa_prefill_topk`` ``slot_order``),
# which emits its selection in that order, and kept by the sparse core
# (``dsa_decode`` / ``dsa_prefill`` ``slot_order``), which reduces the slots
# as they arrive:
#
# ``"selection"``
#     The top-k leaf's own order (its segment layout, its tie order). Every
#     registered leaf and core serves this form; declaring the trait is
#     optional.
# ``"sorted"``
#     Ascending POSITION order of the selected rows, whatever the leaf's tie
#     order, so the reduction is one function of the selected set: invariant
#     across batch compositions, runs and engines. Only the top-k leaf knows a
#     slot's position, so only leaves declaring ``slot_order={"sorted", ...}``
#     serve it and receive the kwarg; a core declaring the trait promises to
#     reduce in the emitted order. Ascending *slot* order is not a canonical
#     order: a request's pages are allocated in arbitrary id order once pages
#     recycle, so the same positions map to differently ordered slots on
#     another engine (or the same engine later), and the reduction's bits
#     would follow the page placement.
#
# The default form first, as the host's ``DSA_SLOT_ORDERS`` lists them.

# Feature a ``dsa_prefill_topk`` leaf declares when its signature takes the
# ``candidate_lens_cpu`` keyword (the host mirror of each token's candidate
# count, from which it sizes its launches without a stream sync). The facade
# hands the mirror to exactly the leaves declaring it, by registry lookup;
# a ``*args, **kwargs`` wrapper that does not declare it never sees it.

# Required when a caller supplies the host mirror of prefill workspace starts.

# Feature a ``dsa_prefill_topk`` leaf declares when its launcher takes index-K
# rows handed to it already in workspace-row order instead of resolving them
# from a plane through ``kv_workspace_slots``: the ``index_k_fp8`` +
# ``index_k_scale`` keywords for an ``fp8_scaled`` plane, ``index_k_bf16`` for
# a ``bf16`` one (the query-context-parallel history gather over page-sharded
# caches produces them). The facade REQUIRES it whenever such rows are passed
# and hands the keywords to declaring leaves only (``_index_k_rows_kwargs``),
# so a leaf that only reads planes is never selected for them -- not by
# ranking, not by an override -- and the failure is a ``NoKernelFoundError``
# at selection, not the leaf raising mid-forward. A host probes the selection
# at construction through :func:`select_dsa_prefill_topk_for_rows`.

# Feature a ``dsa_decode`` or ``dsa_prefill`` leaf declares when it serves
# sparse MQA (q of width ``kv_lora_rank // 2``, ``[K | V]`` latent rows, and
# V-half output of width ``kv_lora_rank // 2``).
SPARSE_MQA_FEATURE = "sparse_mqa"

# Leaves declaring this get `pages` planned once per forward and must not recompact.
INDEX_CANDIDATE_PAGES_FEATURE = "index_candidate_pages"

# Feature a ``dsa_index_candidates`` leaf declares when it takes the
# ``scores_out`` keyword: it writes the scores there (a collective's send
# buffer), -inf for every invalid candidate, and returns the positions as
# their own contiguous matrix. For other leaves the facade copies both
# instead.
INDEX_CANDIDATE_SCORES_OUT_FEATURE = "index_candidate_scores_out"


def _check_logits_dtype(kernel, logits_dtype: torch.dtype) -> KernelSpec:
    # Overrides bypass trait matching; precision remains part of the op contract.
    spec = KernelRegistry.get().get_by_name(kernel.name)
    if logits_dtype not in spec.traits.get("logits_dtype", ()):
        raise NoKernelFoundError(
            f"{kernel.name} does not support logits_dtype={logits_dtype}"
        )
    return spec


# Storage of an index-key plane, read off its dtype (README, "Index-K plane
# formats"): one layout per dtype, never guessed from a row width alone.
_INDEX_K_FP8_GROUP_SIZE = 128
_INDEX_K_SCALE_BYTES = 4


def _index_k_plane_traits(
    index_k_cache: torch.Tensor, head_dim: int, index_k_format: str | None = None
) -> dict:
    """``index_k_format`` / ``index_k_layout`` selection traits of a plane.

    ``uint8`` planes hold FP8 keys with one four-byte scale word per 128
    elements (``"fp8_scaled"``, encoded per ``kvcache/index_k_scale.py``):
    ``"packed"`` as ``[slots, head_dim + 4 *
    head_dim / 128]`` rows, otherwise ``"page_planar"``. ``bfloat16`` planes
    hold the keys unquantized (``"bf16"``) and are only ever ``"packed"``
    ``[slots, head_dim]``. A ``uint8`` plane holds ``"mxfp4"`` keys (E2M1
    codes and one UE8M0 scale per 32 elements, ``[slots, head_dim / 2 +
    head_dim / 8]`` packed) only when the caller says so: the dtype alone
    never selects it.
    """
    if index_k_format not in (None, "fp8_scaled", "bf16", "mxfp4"):
        raise ValueError(f"unknown explicit index_k_format {index_k_format!r}")
    if index_k_format == "mxfp4":
        if index_k_cache.dtype != torch.uint8:
            raise TypeError("an mxfp4 index-K plane is uint8")
        packed = (
            index_k_cache.ndim == 2
            and index_k_cache.shape[1] == head_dim // 2 + head_dim // 32
        )
        return {
            "index_k_format": "mxfp4",
            "index_k_layout": "packed" if packed else "page_planar",
        }
    if index_k_cache.dtype == torch.uint8:
        row_bytes = (
            head_dim + head_dim // _INDEX_K_FP8_GROUP_SIZE * _INDEX_K_SCALE_BYTES
        )
        packed = index_k_cache.ndim == 2 and index_k_cache.shape[1] == row_bytes
        if index_k_format not in (None, "fp8_scaled"):
            raise TypeError(f"a uint8 index-K plane is not {index_k_format!r}")
        return {
            "index_k_format": "fp8_scaled",
            "index_k_layout": "packed" if packed else "page_planar",
        }
    if index_k_cache.dtype == torch.bfloat16:
        if index_k_cache.ndim != 2 or index_k_cache.shape[1] != head_dim:
            raise ValueError(
                "a bf16 index-K plane must be packed [slots, head_dim] = "
                f"[slots, {head_dim}], got {tuple(index_k_cache.shape)}"
            )
        if index_k_format not in (None, "bf16"):
            raise TypeError(f"a bf16 index-K plane is not {index_k_format!r}")
        return {"index_k_format": "bf16", "index_k_layout": "packed"}
    raise TypeError(
        f"index-K plane dtype {index_k_cache.dtype} has no registered format: "
        "uint8 holds FP8 keys with scales (fp8_scaled), bfloat16 holds the keys "
        "unquantized (bf16)"
    )


def _candidate_lens_cpu_kwargs(
    spec: KernelSpec, candidate_lens_cpu: torch.Tensor | None
) -> dict:
    """The ``candidate_lens_cpu`` kwarg for a selected top-k leaf, or nothing.

    Only a leaf registered with ``CANDIDATE_LENS_CPU_FEATURE`` takes the
    keyword; the decision is the registration's, read here, never a signature
    probe on the forward path.
    """
    if candidate_lens_cpu is None or CANDIDATE_LENS_CPU_FEATURE not in spec.features:
        return {}
    return {"candidate_lens_cpu": candidate_lens_cpu}


# The index-K formats whose rows ``dsa_prefill_topk`` takes in workspace-row
# order, and the keywords carrying them (README, "Index-K plane formats").
_INDEX_K_ROW_KEYWORDS = {
    "fp8_scaled": ("index_k_fp8", "index_k_scale"),
    "bf16": ("index_k_bf16",),
}


def _index_k_rows_traits(index_k_format: str) -> dict:
    """``index_k_format`` / ``index_k_layout`` selection traits of index keys
    handed as rows in workspace-row order: the rows of a plane of that format,
    one per workspace row, so always ``"packed"``."""
    if index_k_format not in _INDEX_K_ROW_KEYWORDS:
        raise ValueError(
            "index keys in workspace-row order come in one of "
            f"{sorted(_INDEX_K_ROW_KEYWORDS)}, got {index_k_format!r}"
        )
    return {"index_k_format": index_k_format, "index_k_layout": "packed"}


def _check_index_k_rows(
    index_k_fp8: torch.Tensor | None,
    index_k_scale: torch.Tensor | None,
    index_k_bf16: torch.Tensor | None,
    *,
    head_dim: int,
    workspace_rows: int,
) -> None:
    """Refuse rows that are not one key per workspace row in their format.

    ``index_k_bf16`` is ``[workspace_rows, head_dim]`` bf16; ``index_k_fp8`` is
    ``[workspace_rows, head_dim]`` FP8 bytes (uint8 or float8_e4m3fn) with
    ``index_k_scale`` ``[workspace_rows, head_dim / 128]`` scale words in the
    plane's encoding (``kvcache/index_k_scale.py``).
    """
    if index_k_bf16 is not None:
        if index_k_bf16.dtype != torch.bfloat16 or index_k_bf16.shape != (
            workspace_rows,
            head_dim,
        ):
            raise ValueError(
                "index_k_bf16 holds bf16 rows [workspace_rows, head_dim] = "
                f"[{workspace_rows}, {head_dim}], got {index_k_bf16.dtype} "
                f"{tuple(index_k_bf16.shape)}"
            )
        return
    groups = head_dim // _INDEX_K_FP8_GROUP_SIZE
    if index_k_fp8.dtype not in (
        torch.uint8,
        torch.float8_e4m3fn,
    ) or index_k_fp8.shape != (workspace_rows, head_dim):
        raise ValueError(
            "index_k_fp8 holds FP8 rows [workspace_rows, head_dim] = "
            f"[{workspace_rows}, {head_dim}] as uint8 or float8_e4m3fn, got "
            f"{index_k_fp8.dtype} {tuple(index_k_fp8.shape)}"
        )
    if index_k_scale.dtype not in (
        torch.float32,
        torch.int32,
    ) or index_k_scale.shape != (workspace_rows, groups):
        raise ValueError(
            "index_k_scale holds fp32 scales or int32 UE8M0 words [workspace_rows, "
            f"head_dim / {_INDEX_K_FP8_GROUP_SIZE}] = [{workspace_rows}, {groups}], "
            f"got {index_k_scale.dtype} {tuple(index_k_scale.shape)}"
        )


def _index_k_rows_kwargs(
    kernel,
    *,
    index_k_fp8: torch.Tensor | None,
    index_k_scale: torch.Tensor | None,
    index_k_bf16: torch.Tensor | None,
) -> dict:
    """The workspace-row keywords for a selected top-k leaf, or nothing.

    Only a leaf registered with ``INDEX_K_WORKSPACE_ROWS_FEATURE`` takes them;
    the decision is the registration's, read here, never a signature probe.
    Selection already required the feature for rows (ranking and overrides
    alike), so a leaf without it here is refused rather than handed a keyword
    its launcher does not take.
    """
    if index_k_fp8 is None and index_k_bf16 is None:
        return {}
    if index_k_bf16 is not None:
        return {"index_k_bf16": index_k_bf16}
    return {"index_k_fp8": index_k_fp8, "index_k_scale": index_k_scale}


def dsa_topk_tie_order_features() -> frozenset[str]:
    """Features that a model with FlashInfer's tie order requires of its DSA
    top-k leaves: ``FLASHINFER_TIE_ORDER_FEATURE`` where this platform has a
    decode and a prefill leaf that declare it. Other platforms keep the leaves
    they select."""
    required = frozenset({FLASHINFER_TIE_ORDER_FEATURE})
    declared = all(
        KernelRegistry.get().get_for_operator(
            "attention", operator, features=required, platform=current_platform()
        )
        for operator in ("dsa_decode_topk", "dsa_prefill_topk")
    )
    return required if declared else frozenset()


def select_dsa_prefill_topk_for_rows(
    *,
    logits_dtype: torch.dtype,
    index_k_format: str,
    q_dtype: torch.dtype,
    weights_dtype: torch.dtype,
    index_heads: int,
    head_dim: int,
    topk: int,
    page_size: int | None,
    batch_invariant: bool,
    solution: str | None,
) -> str:
    """Select, without running it, the ``dsa_prefill_topk`` leaf for index keys
    handed as rows in workspace-row order of ``index_k_format``.

    The selection :func:`dsa_prefill_topk` makes for ``index_k_fp8`` +
    ``index_k_scale`` (``"fp8_scaled"``) or ``index_k_bf16`` (``"bf16"``):
    the rows' format and layout traits plus ``INDEX_K_WORKSPACE_ROWS_FEATURE``
    required. A host whose sharded prefill will hand such rows (the
    query-context-parallel history gather over page-sharded caches) calls this
    at construction so a platform without a declaring leaf fails at startup
    rather than in the first sharded prefill.

    Args:
        logits_dtype: FP32 or BF16 head-weight reduction and score storage.
        index_k_format: The plane format the rows are packed in, one of
            ``"fp8_scaled"`` or ``"bf16"``.
        q_dtype: dtype of the indexer query the leaf will score.
        weights_dtype: dtype of the per-token/head weights.
        index_heads: Indexer heads, the ``index_heads`` trait.
        head_dim: Key width, the ``head_dim`` trait.
        topk: Candidates selected per row, the ``topk`` trait.
        page_size: KV cache page size, the ``page_size`` trait (a leaf pinned
            to one is not selected without it), or ``None``.
        batch_invariant: Whether the ``batch_invariant`` feature is required
            too, as the forward will require it.
        solution: Restrict selection to a registered solution, as the forward
            will.

    Returns:
        The selected kernel's name.

    Raises:
        NoKernelFoundError: No registered leaf declares the feature for the
            format with these traits on this platform.
    """
    traits = {
        "logits_dtype": logits_dtype,
        "index_heads": int(index_heads),
        "head_dim": int(head_dim),
        "page_size": None if page_size is None else int(page_size),
        "topk": int(topk),
        **_index_k_rows_traits(index_k_format),
    }
    required_features = {INDEX_K_WORKSPACE_ROWS_FEATURE}
    if batch_invariant:
        required_features.add("batch_invariant")
    kernel = select_kernel(
        "attention",
        "dsa_prefill_topk",
        format_signature(
            q=dense_tensor_format(q_dtype), weights=dense_tensor_format(weights_dtype)
        ),
        traits=traits,
        features=frozenset(required_features),
        solution=solution,
    )
    _check_logits_dtype(kernel, logits_dtype)
    return kernel.name


def _slot_order_kwargs(spec: KernelSpec, slot_order: str, *, role: str) -> dict:
    """The ``slot_order`` kwarg for a selected leaf or core, refusing what it cannot do.

    A kernel declaring the trait was already matched on it and takes the
    kwarg. A silent one serves ``"selection"`` implicitly -- a top-k leaf
    (``role="top-k"``) emits its own order, a core (``role="core"``) reduces
    the slots as they arrive -- and cannot promise ``"sorted"``.
    """
    if slot_order not in SLOT_ORDERS:
        raise ValueError(
            f"slot_order must be one of {list(SLOT_ORDERS)}, got {slot_order!r}"
        )
    if "slot_order" not in spec.traits:
        if slot_order == "sorted":
            what = (
                "emits its selection in its own order"
                if role == "top-k"
                else "reduces the selected slots in the top-k leaf's order"
            )
            raise ValueError(
                f"DSA kernel {spec.name!r} does not declare the slot_order "
                f"trait: it {what} and cannot promise slot_order='sorted'; "
                "select a kernel declaring the trait through solution="
            )
        return {}
    declared = spec.traits["slot_order"]
    if slot_order not in declared:
        raise ValueError(
            f"DSA kernel {spec.name!r} declares slot_order {sorted(declared)} "
            f"and cannot serve slot_order={slot_order!r}"
        )
    return {"slot_order": slot_order}


def _sorted_top_k_leaf(
    mode: str,
    kernel,
    signature,
    traits: dict,
    features: frozenset[str],
    *,
    solution: str | None,
    override: str | None,
):
    """The highest-ranked top-k leaf promising sorted slots, for an unplanned
    call asking for them.

    Ranking ignores the promise (a leaf silent on ``slot_order`` still
    matches), so a faster leaf that emits its own order can outrank every
    leaf able to sort. Keep ``kernel`` when it declares ``"sorted"``, when
    an override (call site, context or environment) pinned it, or when no
    declaring leaf matches (``_slot_order_kwargs`` then names the missing
    promise).
    """
    registry = KernelRegistry.get()
    spec = registry.get_by_name(kernel.name)
    if resolve_kernel_override("attention", mode, override) is not None or (
        spec is not None and "sorted" in spec.traits.get("slot_order", ())
    ):
        return kernel
    key = (
        "attention",
        mode,
        "sorted_slot_order",
        current_platform().arch,
        signature,
        features,
        tuple(sorted(traits.items())),
        solution,
    )
    cached = registry.cache_get(key)
    if cached is not None:
        return cached
    if registry.missed_selection(key) is not None:
        return kernel

    def choose():
        return KernelPlan.select(
            "attention",
            mode,
            signature,
            features=features,
            static_traits={**traits, "slot_order": "sorted"},
            variable_traits=frozenset(),
            declared_traits=frozenset({"slot_order"}),
            solution=solution,
            ignore_layout=False,
        ).spec

    try:
        # Bind and cache at one registry revision, as select_kernel does.
        _, sorted_kernel = registry.bind_selection(choose, cache_key=key)
    except NoKernelFoundError:
        return kernel
    return sorted_kernel


def _sparse_mqa_kwargs(spec: KernelSpec, sparse_mqa: bool) -> dict:
    """The ``sparse_mqa`` kwarg for a selected core, refusing leaves that cannot serve it."""
    if SPARSE_MQA_FEATURE in spec.features:
        return {"sparse_mqa": sparse_mqa}
    if sparse_mqa:
        raise ValueError(
            f"DSA kernel {spec.name!r} does not declare the {SPARSE_MQA_FEATURE!r} feature"
        )
    return {}


# ===-----------------------------------------------------------------------===#
# DSA Kernels
# ===-----------------------------------------------------------------------===#


def dsa_decode(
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
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    override: str | None = None,
    solution: str | None = None,
    kv_seq_lens: torch.Tensor | None = None,
    *,
    slot_order: str,
    kernel_plan: KernelPlan | None = None,
) -> AttentionResult:
    """Sparse DSA decode over selected global KV slots.

    Args:
        q: Absorbed MLA query with shape [tokens, heads, R + D_rope] or
            [batch, q_len, heads, R + D_rope].
        kv_cache: Regular compressed MLA KV cache, flat [slots, dim] or paged.
        sparse_kv_cache: Packed sparse DSA KV cache, flat [slots, row_bytes] or
            paged.
        topk_slots: Global KV slot ids with shape [tokens, topk]. Invalid
            entries are -1.
        topk_lens: Valid selected-slot count per token, or None when the
            implementation relies on -1 padding.
        max_seqlen_k: Maximum dense visible context length for this batch.
        qk_nope_head_dim: Original non-RoPE q/k dimension.
        kv_lora_rank: MLA latent rank and output head dimension.
        qk_rope_head_dim: RoPE q/k dimension.
        softmax_scale: Scale applied to attention logits.
        page_size: KV cache page size.
        q_len_per_req: Query rows per request.
        kv_seq_lens: Optional physical KV length for every query row. Sparse
            backends that gather direct global slots use this separately from
            ``topk_lens``, which describes the selected sparse width.
        logit_cap: Optional logit cap.
        k_scale: KV scale multiplier for FP8 backends.
        return_lse: Whether to return LSE in addition to output.
        out: Optional output buffer.
        override: Optional exact kernel override name.
        solution: Optional kernel solution to force through normal selection.
        kernel_plan: Initialization-time choice; inputs are validated without reselection.
        slot_order: The order the selected slots are reduced in, one of
            ``SLOT_ORDERS``: ``"selection"`` (as the top-k leaf emitted them;
            every kernel) or ``"sorted"`` (the ascending position order the
            top-k leaf emitted under the same ``slot_order``; only cores
            declaring the ``slot_order`` trait, which receive it as a keyword
            and promise to reduce in the emitted order rather than by slot).
            Required keyword.

    Returns:
        Latent DSA attention output, or ``(out, lse)`` when ``return_lse=True``.
        Partials come back in the query dtype (each context shard is rounded
        before aggregation); only the LSE stays FP32 for the cross-shard merge.
    """
    return _dsa_decode(
        q,
        kv_cache,
        sparse_kv_cache,
        topk_slots,
        topk_lens,
        max_seqlen_k,
        qk_nope_head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        softmax_scale,
        page_size,
        q_len_per_req,
        logit_cap,
        k_scale,
        return_lse,
        out,
        override,
        solution,
        kv_seq_lens,
        slot_order=slot_order,
        sparse_mqa=False,
        kernel_plan=kernel_plan,
    )


def dsa_sparse_mqa_decode(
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
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    override: str | None = None,
    solution: str | None = None,
    kv_seq_lens: torch.Tensor | None = None,
    *,
    slot_order: str,
    kernel_plan: KernelPlan | None = None,
) -> AttentionResult:
    """Sparse-MQA decode over selected global KV slots: the arguments of
    :func:`dsa_decode`, for a ``[K | V]`` latent cache with
    ``kv_lora_rank = 2 * head_dim`` and ``qk_rope_head_dim = 0``. Only cores
    declaring the ``sparse_mqa`` feature serve it; the output is
    ``[tokens, heads, head_dim]``."""
    return _dsa_decode(
        q,
        kv_cache,
        sparse_kv_cache,
        topk_slots,
        topk_lens,
        max_seqlen_k,
        qk_nope_head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        softmax_scale,
        page_size,
        q_len_per_req,
        logit_cap,
        k_scale,
        return_lse,
        out,
        override,
        solution,
        kv_seq_lens,
        slot_order=slot_order,
        sparse_mqa=True,
        kernel_plan=kernel_plan,
    )


def _dsa_decode(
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
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    override: str | None = None,
    solution: str | None = None,
    kv_seq_lens: torch.Tensor | None = None,
    *,
    slot_order: str,
    sparse_mqa: bool,
    kernel_plan: KernelPlan | None = None,
) -> AttentionResult:
    """:func:`dsa_decode` and :func:`dsa_sparse_mqa_decode`, which select
    ordinary DSA or sparse MQA cores with ``sparse_mqa``."""
    if q.dim() == 4:
        batch_size, q_len, num_heads, head_dim = q.shape
        tokens = batch_size * q_len
    else:
        tokens, num_heads, head_dim = q.shape
        q_len = int(q_len_per_req)
        batch_size = tokens // q_len

    traits = {
        "num_heads": int(num_heads),
        "q_len": int(q_len_per_req),
        "qk_nope_head_dim": int(qk_nope_head_dim),
        "kv_lora_rank": int(kv_lora_rank),
        "qk_rope_head_dim": int(qk_rope_head_dim),
        "page_size": int(page_size),
        "topk": int(topk_slots.shape[-1]),
        "has_kv_cache": kv_cache is not None,
        "has_sparse_kv_cache": sparse_kv_cache is not None,
        "logit_cap": logit_cap != 0.0,
        "return_lse": return_lse,
        "topk_layout": "global_slots",
        "slot_order": slot_order,
        "sparse_mqa": bool(sparse_mqa),
    }
    required_features = frozenset({SPARSE_MQA_FEATURE}) if sparse_mqa else None
    signature = attention_format_signature(q=q)
    if kernel_plan is not None:
        kernel_plan.validate(
            "attention",
            "dsa_decode",
            signature,
            traits=traits,
            features=required_features,
            solution=solution,
            override=override,
        )
        kernel, spec = kernel_plan.kernel, kernel_plan.spec
    else:
        kernel = select_kernel(
            "attention",
            "dsa_decode",
            signature,
            traits=traits,
            features=required_features,
            solution=solution,
            override=override,
        )
        spec = KernelRegistry.get().get_by_name(kernel.name)
    slot_order_kwargs = _slot_order_kwargs(spec, slot_order, role="core")
    sparse_mqa_kwargs = _sparse_mqa_kwargs(spec, sparse_mqa)
    shape_params = {
        "batch_size": batch_size,
        "q_len": q_len,
        "tokens": tokens,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "topk": topk_slots.shape[-1],
        "page_size": int(page_size),
        "max_seqlen_k": int(max_seqlen_k),
    }
    ShapeCapture.get().record(
        "attention", "dsa_decode", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention", "dsa_decode", q.dtype, kernel_name=kernel.name, **shape_params
    ):
        return kernel(
            q=q,
            kv_cache=kv_cache,
            sparse_kv_cache=sparse_kv_cache,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seqlen_k=max_seqlen_k,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            page_size=page_size,
            q_len_per_req=q_len_per_req,
            kv_seq_lens=kv_seq_lens,
            logit_cap=logit_cap,
            k_scale=k_scale,
            return_lse=return_lse,
            out=out,
            enable_pdl=pdl_enabled(),
            **slot_order_kwargs,
            **sparse_mqa_kwargs,
        )


def _projected_value_traits(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    value_head_dim: int,
    q_len_per_req: int,
    gated: bool,
) -> dict:
    """The projected decode's traits, its leaves' ``problem_filter`` reading
    the sizes."""
    return {
        "q_len": int(q_len_per_req),
        "kv_lora_rank": int(kv_lora_rank),
        "qk_rope_head_dim": int(qk_rope_head_dim),
        "topk": int(topk),
        "logit_cap": False,
        "topk_layout": "global_slots",
        "gate_kind": "sigmoid" if gated else "none",
        "tokens": int(tokens),
        "heads": int(heads),
        "q_dtype": q_dtype,
        "kv_dtype": kv_dtype,
        "value_head_dim": int(value_head_dim),
    }


def dsa_decode_projected_value_supported(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    value_head_dim: int,
    q_len_per_req: int,
    gated: bool,
    solution: str | None = None,
) -> bool:
    """Whether :func:`dsa_decode_projected_value` serves a decode of this size.

    Host values only: the selection the launch makes for these sizes, whose
    leaves' ``problem_filter`` refuses sizes they cannot take. Platforms
    without a leaf are refused.

    Args:
        tokens: Query rows.
        heads: Query heads.
        topk: Selected-slot width.
        q_dtype: The query's dtype as the core reads it.
        kv_dtype: The KV cache's dtype.
        kv_lora_rank: MLA latent rank.
        qk_rope_head_dim: RoPE q/k dimension.
        value_head_dim: Projected values per head.
        q_len_per_req: Query rows per request.
        gated: Whether the projection applies a sigmoid gate.
        solution: As for :func:`dsa_decode_projected_value`.
    """
    return _selects(
        "dsa_decode_projected_value",
        format_signature(q=dense_tensor_format(q_dtype)),
        _projected_value_traits(
            tokens=tokens,
            heads=heads,
            topk=topk,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            value_head_dim=value_head_dim,
            q_len_per_req=q_len_per_req,
            gated=gated,
        ),
        solution,
    )


def dsa_decode_projected_value(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    value_weight: torch.Tensor,
    *,
    gate: torch.Tensor | None,
    out: torch.Tensor,
    q_len_per_req: int = 1,
    k_scale: float = 1.0,
    solution: str | None = None,
    slot_order: str,
    fp8_out: torch.Tensor | None = None,
    fp8_scales_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """:func:`dsa_decode` with the per-head value projection of its latent,
    ``mla_project_value(latent, value_weight, gate=gate, out=out)``: the key
    splits merge straight into the projected rows.

    Args:
        q: Absorbed MLA query ``[tokens, heads, R + D_rope]``.
        kv_cache: Regular compressed MLA KV cache, flat ``[slots, dim]`` or
            paged.
        value_weight: Per-head projection ``[heads, R, value_head_dim]``.
        gate: Optional raw sigmoid gate ``[tokens, heads * value_head_dim]``.
        out: Contiguous ``[tokens, heads * value_head_dim]`` output.
        fp8_out: Optional contiguous ``torch.float8_e4m3fn`` codes of
            ``out``'s shape. With ``fp8_scales_out`` (given exactly when this
            is) the leaf also quantizes the BF16 ``out`` rows per 128-column
            group for an FP8 block-scale GEMM, bit for bit as the token-group
            quantizer's reciprocal form does (scale ``max(amax, 1e-10) /
            448``, codes ``clamp(x * (1 / scale))``). ``out`` is unchanged by
            them. Every leaf of this op fills them in its own launch (on
            gfx950, an epilogue of the projected reduction), so there is no
            separate quantization; ``value_head_dim`` must be a multiple of
            128.
        fp8_scales_out: Optional contiguous FP32 ``[tokens, heads *
            value_head_dim / 128]`` scales, one a row and group.
        Others: As for :func:`dsa_decode`.

    Returns:
        ``out``: what :func:`dsa_decode` then :func:`mla_project_value`
        give, bit for bit where the leaf repeats both launches' rounding
        (gfx950's grouped decode GEMM shape) and otherwise within a BF16
        step (see the leaf). Raises ``NoKernelFoundError`` for a size
        :func:`dsa_decode_projected_value_supported` refuses.
    """
    tokens, num_heads, head_dim = q.shape
    kernel = select_kernel(
        "attention",
        "dsa_decode_projected_value",
        attention_format_signature(q=q),
        traits={
            **_projected_value_traits(
                tokens=tokens,
                heads=num_heads,
                topk=topk_slots.shape[-1],
                q_dtype=q.dtype,
                kv_dtype=kv_cache.dtype,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
                value_head_dim=value_weight.shape[2],
                q_len_per_req=q_len_per_req,
                gated=gate is not None,
            ),
            "qk_nope_head_dim": int(qk_nope_head_dim),
            "page_size": int(page_size),
            "slot_order": slot_order,
        },
        solution=solution,
    )
    slot_order_kwargs = _slot_order_kwargs(
        KernelRegistry.get().get_by_name(kernel.name), slot_order, role="core"
    )
    shape_params = {
        "tokens": tokens,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "topk": topk_slots.shape[-1],
        "page_size": int(page_size),
        "value_head_dim": value_weight.shape[2],
    }
    ShapeCapture.get().record(
        "attention", "dsa_decode_projected_value", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention",
        "dsa_decode_projected_value",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            kv_cache=kv_cache,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seqlen_k=max_seqlen_k,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            page_size=page_size,
            value_weight=value_weight,
            gate=gate,
            out=out,
            fp8_out=fp8_out,
            fp8_scales_out=fp8_scales_out,
            q_len_per_req=q_len_per_req,
            k_scale=k_scale,
            **slot_order_kwargs,
        )


def dsa_prefill(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    override: str | None = None,
    solution: str | None = None,
    kv_seq_lens: torch.Tensor | None = None,
    *,
    slot_order: str,
    kernel_plan: KernelPlan | None = None,
) -> AttentionResult:
    """Sparse DSA prefill over selected global KV slots.

    Args:
        q: Absorbed MLA query with shape [tokens, heads, R + D_rope] or
            [batch, q_len, heads, R + D_rope].
        kv_cache: Regular compressed MLA KV cache, flat [slots, dim] or paged.
        sparse_kv_cache: Packed sparse DSA KV cache, flat [slots, row_bytes] or
            paged.
        topk_slots: Global KV slot ids with shape [tokens, topk]. Invalid
            entries are -1.
        topk_lens: Valid selected-slot count per token.
        max_seqlen_k: Maximum dense visible context length for this batch.
        qk_nope_head_dim: Original non-RoPE q/k dimension.
        kv_lora_rank: MLA latent rank and output head dimension.
        qk_rope_head_dim: RoPE q/k dimension.
        softmax_scale: Scale applied to attention logits.
        page_size: KV cache page size.
        kv_seq_lens: Optional physical KV length for every query row. Sparse
            backends that gather direct global slots use this separately from
            ``topk_lens``, which describes the selected sparse width.
        logit_cap: Optional logit cap.
        k_scale: KV scale multiplier for FP8 backends.
        return_lse: Whether to return LSE in addition to output.
        out: Optional output buffer.
        override: Optional exact kernel override name.
        solution: Optional kernel solution to force through normal selection.
        kernel_plan: Initialization-time choice; inputs are validated without reselection.
        slot_order: The order the selected slots are reduced in, as for
            :func:`dsa_decode`. Required keyword.

    Returns:
        Latent DSA attention output, or ``(out, lse)`` when ``return_lse=True``.
    """
    return _dsa_prefill(
        q,
        kv_cache,
        sparse_kv_cache,
        topk_slots,
        topk_lens,
        max_seqlen_k,
        qk_nope_head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        softmax_scale,
        page_size,
        logit_cap,
        k_scale,
        return_lse,
        out,
        override,
        solution,
        kv_seq_lens,
        slot_order=slot_order,
        sparse_mqa=False,
        kernel_plan=kernel_plan,
    )


def dsa_sparse_mqa_prefill(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    override: str | None = None,
    solution: str | None = None,
    kv_seq_lens: torch.Tensor | None = None,
    *,
    slot_order: str,
    kernel_plan: KernelPlan | None = None,
) -> AttentionResult:
    """Sparse-MQA prefill over selected global KV slots: the arguments of
    :func:`dsa_prefill`, for a ``[K | V]`` latent cache with
    ``kv_lora_rank = 2 * head_dim`` and ``qk_rope_head_dim = 0``. Only cores
    declaring the ``sparse_mqa`` feature serve it; the output is
    ``[tokens, heads, head_dim]``."""
    return _dsa_prefill(
        q,
        kv_cache,
        sparse_kv_cache,
        topk_slots,
        topk_lens,
        max_seqlen_k,
        qk_nope_head_dim,
        kv_lora_rank,
        qk_rope_head_dim,
        softmax_scale,
        page_size,
        logit_cap,
        k_scale,
        return_lse,
        out,
        override,
        solution,
        kv_seq_lens,
        slot_order=slot_order,
        sparse_mqa=True,
        kernel_plan=kernel_plan,
    )


def _dsa_prefill(
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    override: str | None = None,
    solution: str | None = None,
    kv_seq_lens: torch.Tensor | None = None,
    *,
    slot_order: str,
    sparse_mqa: bool,
    kernel_plan: KernelPlan | None = None,
) -> AttentionResult:
    """:func:`dsa_prefill` and :func:`dsa_sparse_mqa_prefill`, which select
    ordinary DSA or sparse MQA cores with ``sparse_mqa``."""
    if q.dim() == 4:
        batch_size, q_len, num_heads, head_dim = q.shape
        tokens = batch_size * q_len
    else:
        tokens, num_heads, head_dim = q.shape
        q_len = 1
        batch_size = tokens

    traits = {
        "q_len": 1,
        "qk_nope_head_dim": int(qk_nope_head_dim),
        "kv_lora_rank": int(kv_lora_rank),
        "qk_rope_head_dim": int(qk_rope_head_dim),
        "page_size": int(page_size),
        "topk": int(topk_slots.shape[-1]),
        "has_kv_cache": kv_cache is not None,
        "has_sparse_kv_cache": sparse_kv_cache is not None,
        "logit_cap": logit_cap != 0.0,
        "return_lse": return_lse,
        "topk_layout": "global_slots",
        "slot_order": slot_order,
        "sparse_mqa": bool(sparse_mqa),
    }
    if sparse_mqa:
        # Sparse MQA cores bound their head count (the CuTe DSL core to 32).
        traits["num_heads"] = int(num_heads)
    required_features = frozenset({SPARSE_MQA_FEATURE}) if sparse_mqa else None
    signature = attention_format_signature(q=q)
    if kernel_plan is not None:
        kernel_plan.validate(
            "attention",
            "dsa_prefill",
            signature,
            traits=traits,
            features=required_features,
            solution=solution,
            override=override,
        )
        kernel, spec = kernel_plan.kernel, kernel_plan.spec
    else:
        kernel = select_kernel(
            "attention",
            "dsa_prefill",
            signature,
            traits=traits,
            features=required_features,
            solution=solution,
            override=override,
        )
        spec = KernelRegistry.get().get_by_name(kernel.name)
    slot_order_kwargs = _slot_order_kwargs(spec, slot_order, role="core")
    sparse_mqa_kwargs = _sparse_mqa_kwargs(spec, sparse_mqa)
    shape_params = {
        "batch_size": batch_size,
        "q_len": q_len,
        "tokens": tokens,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "topk": topk_slots.shape[-1],
        "page_size": int(page_size),
        "max_seqlen_k": int(max_seqlen_k),
    }
    ShapeCapture.get().record(
        "attention", "dsa_prefill", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention", "dsa_prefill", q.dtype, kernel_name=kernel.name, **shape_params
    ):
        return kernel(
            q=q,
            kv_cache=kv_cache,
            sparse_kv_cache=sparse_kv_cache,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seqlen_k=max_seqlen_k,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            page_size=page_size,
            q_len_per_req=1,
            kv_seq_lens=kv_seq_lens,
            logit_cap=logit_cap,
            k_scale=k_scale,
            return_lse=return_lse,
            out=out,
            enable_pdl=pdl_enabled(),
            **slot_order_kwargs,
            **sparse_mqa_kwargs,
        )


def dsa_decode_dcp_records_supported(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    solution: str | None = None,
) -> bool:
    """Whether :func:`dsa_decode_dcp_records` serves a decode of this size.

    Host values only, so every rank of a KVP group decides alike before the
    query gather: the selection the launch makes for these sizes, whose
    leaves' ``problem_filter`` refuses sizes they cannot take. Platforms
    without a leaf are refused.

    Args:
        tokens: Query rows.
        heads: Gathered query heads, every rank's.
        topk: Selected-slot width.
        q_dtype: The query's dtype.
        kv_dtype: The KV cache's dtype.
        kv_lora_rank: MLA latent rank.
        qk_rope_head_dim: RoPE q/k dimension.
        solution: As for :func:`dsa_decode_dcp_records`.
    """
    return _selects(
        "dsa_decode_dcp_records",
        format_signature(q=dense_tensor_format(q_dtype)),
        {
            **_dcp_records_size_traits(
                tokens=tokens,
                heads=heads,
                topk=topk,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
            ),
            "kv_lora_rank": int(kv_lora_rank),
            "qk_rope_head_dim": int(qk_rope_head_dim),
        },
        solution,
    )


def _dcp_records_size_traits(
    *, tokens: int, heads: int, topk: int, q_dtype: torch.dtype, kv_dtype: torch.dtype
) -> dict:
    """The DCP records ops' size traits, which their leaves' ``problem_filter``
    checks: query rows, every rank's heads, the selection width and the
    query and cache dtypes."""
    return {
        "tokens": int(tokens),
        "heads": int(heads),
        "topk": int(topk),
        "q_dtype": q_dtype,
        "kv_dtype": kv_dtype,
    }


def dsa_decode_dcp_records_workspace_bytes(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> int:
    """Bytes of the ``workspace`` :func:`dsa_decode_dcp_records` writes for a
    decode of this size, which :func:`dsa_decode_dcp_records_supported`
    accepts: its key splits, the records first. Host values only; arguments
    as for :func:`dsa_decode_dcp_records_supported`."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
        gluon_dsa_decode_dcp_records_workspace_bytes_gfx950,
    )

    return gluon_dsa_decode_dcp_records_workspace_bytes_gfx950(
        tokens=tokens,
        heads=heads,
        topk=topk,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )


def dsa_decode_dcp_records(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    q_len_per_req: int = 1,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    solution: str | None = None,
    *,
    slot_order: str,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse DSA decode of KVP-gathered query heads, written as DCP records:
    :func:`dsa_prefill_dcp_records` for decode.

    Args:
        q: As for :func:`dsa_prefill_dcp_records`; each rank's rows are read
            in place when contiguous, however far apart the ranks lie, as a
            query gathered inside a larger chunk.
        q_len_per_req: Query rows per request.
        workspace: Optional flat contiguous int32 storage of at least
            :func:`dsa_decode_dcp_records_workspace_bytes` bytes for the key
            splits, such as a buffer the records' exchange reads in place.
        Others: As for :func:`dsa_prefill_dcp_records`; ``slot_order`` as
            for :func:`dsa_decode`.

    Returns:
        The records ``dispatch_dcp_attention_partials`` packs from
        ``dsa_decode(..., return_lse=True)`` on the token-major gather,
        leading ``workspace`` when given. A row splits its keys by its own
        live length and the launch's size, so a short one, as one near its
        rank's share of the selection, may split less than that decode and
        round differently; a row long enough for all its splits matches it
        bit for bit. Raises ``NoKernelFoundError`` for a size
        :func:`dsa_decode_dcp_records_supported` refuses.
    """
    return _dsa_dcp_records(
        "dsa_decode_dcp_records",
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=page_size,
        logit_cap=logit_cap,
        k_scale=k_scale,
        solution=solution,
        slot_order=slot_order,
        traits={"q_len": int(q_len_per_req)},
        launch={"workspace": workspace},
    )


def _dsa_dcp_records(
    op: str,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    logit_cap: float,
    k_scale: float,
    solution: str | None,
    slot_order: str,
    traits: dict,
    launch: dict,
) -> torch.Tensor:
    """The DCP records facades' selection and launch of ``op``, with its own
    ``traits`` and leaf arguments (``launch``)."""
    if q.dim() != 4:
        raise ValueError(
            f"{op} takes a rank-major query "
            f"[ranks, tokens, local_heads, head_dim], got {tuple(q.shape)}"
        )
    degree, tokens, local_heads, head_dim = q.shape
    if topk_slots.dim() != 2 or topk_slots.shape[0] != tokens:
        raise ValueError(
            f"DSA records selection {tuple(topk_slots.shape)} does not match "
            f"{tokens} query rows"
        )
    if topk_lens.shape != (tokens,):
        raise ValueError(
            f"DSA records lengths {tuple(topk_lens.shape)} do not match "
            f"{tokens} query rows"
        )
    traits = {
        **traits,
        **_dcp_records_size_traits(
            tokens=tokens,
            heads=degree * local_heads,
            topk=topk_slots.shape[-1],
            q_dtype=q.dtype,
            kv_dtype=kv_cache.dtype,
        ),
        "qk_nope_head_dim": int(qk_nope_head_dim),
        "kv_lora_rank": int(kv_lora_rank),
        "qk_rope_head_dim": int(qk_rope_head_dim),
        "page_size": int(page_size),
        "logit_cap": logit_cap != 0.0,
        "topk_layout": "global_slots",
        "slot_order": slot_order,
    }
    kernel = select_kernel(
        "attention",
        op,
        attention_format_signature(q=q),
        traits=traits,
        solution=solution,
    )
    slot_order_kwargs = _slot_order_kwargs(
        KernelRegistry.get().get_by_name(kernel.name), slot_order, role="core"
    )
    shape_params = {
        "degree": degree,
        "tokens": tokens,
        "local_heads": local_heads,
        "head_dim": head_dim,
        "topk": topk_slots.shape[-1],
        "page_size": int(page_size),
    }
    ShapeCapture.get().record("attention", op, kernel.name, q.dtype, shape_params)
    with kernel_scope(
        "attention",
        op,
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            kv_cache=kv_cache,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            page_size=page_size,
            logit_cap=logit_cap,
            k_scale=k_scale,
            **launch,
            **slot_order_kwargs,
        )


def dsa_prefill_dcp_records_supported(
    *,
    tokens: int,
    heads: int,
    topk: int,
    q_dtype: torch.dtype,
    solution: str | None = None,
) -> bool:
    """Whether :func:`dsa_prefill_dcp_records` serves a prefill of this size.

    Host values only, so every rank of a KVP group decides alike before the
    query gather: the selection the launch makes for these sizes. The
    portable Triton leaf's ``problem_filter`` decides by its launch
    geometry: it runs one split per row, which matches ``dsa_prefill``'s
    Triton launch only when that launch does not split the keys either (a
    grid of at least about one program per SM).

    Args:
        tokens: Query rows.
        heads: Gathered query heads, every rank's.
        topk: Selected-slot width.
        q_dtype: The query's dtype.
        solution: As for :func:`dsa_prefill_dcp_records`.

    Returns:
        True when the records hold the bits the Triton ``dsa_prefill`` plus
        ``dispatch_dcp_attention_partials`` would produce.
    """
    return _selects(
        "dsa_prefill_dcp_records",
        format_signature(q=dense_tensor_format(q_dtype)),
        {"tokens": int(tokens), "heads": int(heads), "topk": int(topk)},
        solution,
    )


def dsa_prefill_dcp_records(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    logit_cap: float = 0.0,
    k_scale: float = 1.0,
    solution: str | None = None,
    *,
    slot_order: str,
) -> torch.Tensor:
    """Sparse DSA prefill of KVP-gathered query heads, written as DCP records.

    The head-sharded KVP prefill gathers every rank's query heads, attends
    this rank's pages with all of them and sends each head's partial output
    and LSE to the rank owning the head. This op reads the gathered heads
    rank-major, as an all-gather lands them, and writes the records the
    partials exchange sends, so neither a relayout before the core nor a
    repack after it runs. It has its own op name: a ``dsa_prefill``
    registration would make it a candidate for ordinary prefill calls.

    Args:
        q: Absorbed MLA query ``[ranks, tokens, local_heads, R + D_rope]``:
            rank ``r``'s TP heads at ``q[r]`` (``gather_query_heads_rank_major``),
            BF16 or FP8 E4M3.
        kv_cache: Dense compressed MLA KV cache, flat ``[slots, dim]`` or
            paged; this rank's pages.
        topk_slots: Local KV slots ``[tokens, topk]``, ``-1`` where invalid.
        topk_lens: Live selected-slot count per token (int32 ``[tokens]``).
        qk_nope_head_dim: Original non-RoPE q/k dimension.
        kv_lora_rank: MLA latent rank and output head dimension.
        qk_rope_head_dim: RoPE q/k dimension.
        softmax_scale: Scale applied to attention logits.
        page_size: KV cache page size.
        logit_cap: Optional logit cap (no leaf supports one).
        k_scale: KV scale multiplier for FP8 caches.
        solution: Optional kernel solution to force through normal selection.
        slot_order: As for :func:`dsa_prefill`. Required keyword.

    Returns:
        Contiguous int32 ``[ranks, tokens, local_heads, kv_lora_rank / 2 + 1]``:
        bit for bit the records ``dispatch_dcp_attention_partials(out, lse,
        degree=ranks)`` packs from ``dsa_prefill(..., return_lse=True)`` on the
        token-major gather (head ``r * local_heads + h``): BF16 output pairs,
        low half first, then the natural-log FP32 LSE; an empty row is zero
        output with ``-inf`` LSE. Raises ``NoKernelFoundError`` for a size
        :func:`dsa_prefill_dcp_records_supported` refuses.
    """
    return _dsa_dcp_records(
        "dsa_prefill_dcp_records",
        q,
        kv_cache,
        topk_slots,
        topk_lens,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=page_size,
        logit_cap=logit_cap,
        k_scale=k_scale,
        solution=solution,
        slot_order=slot_order,
        traits={},
        launch={},
    )


@dataclass(frozen=True)
class DSAIndexCandidatePlan:
    """KVP scorer, compact page view and schedule for one shared decode tile."""

    kernel_plan: KernelPlan
    pages: DSAIndexCandidatePages
    schedule: object | None

    @property
    def trt_overlap_sms(self) -> int:
        """Overlap grid size, also available before allocating its schedule."""
        assert isinstance(self.schedule, torch.Tensor)
        # The ordinary schedule has one boundary per SM plus the end sentinel.
        sm_count = self.schedule.shape[0] - 1
        return sm_count - 2 if sm_count > 2 else sm_count

    @functools.cached_property
    def trt_schedule_for_overlap(self) -> torch.Tensor:
        """Leave room for the concurrent query gather without changing the shared grid."""
        from tokenspeed_kernel.ops.attention.dsa.trtllm_cutedsl import _paged_schedule

        assert isinstance(self.schedule, torch.Tensor)
        num_sms = self.trt_overlap_sms
        if num_sms == self.schedule.shape[0] - 1:
            return self.schedule
        return _paged_schedule(
            self.pages.lengths.view(-1, self.pages.query_group_size),
            skip_scoring_up_to=0,
            out=None,
            num_sms=num_sms,
        )


@dataclass(frozen=True)
class DSAIndexCandidatePages:
    """Compact owned Index-K pages shared across the layers of one forward.

    Rows in each verify group list the last query's local physical pages
    (``pages``) and logical page columns (``positions``). Each row retains its
    own visible token count (``lengths``, ``[rows, 1]``), as
    ``compact_index_pages`` lays them out. A generic candidate plan can
    restrict the pages to a particular kernel. Full-width decode pages
    are independent of the scorer.

    Pages planned at the table's width hold every owned page and carry no
    ``overflow``. Pages planned narrower (``plan_dsa_index_candidates``'
    ``columns``) carry ``overflow``, ``[rows]`` int32: the owned pages a row
    left out, zero for a row that fits. A row that overflows keeps its first
    pages and a length that counts only them, so scoring never leaves the
    row, but it scores less than its window.
    """

    kernel: str | None
    pages: torch.Tensor
    positions: torch.Tensor
    lengths: torch.Tensor
    query_group_size: int
    overflow: torch.Tensor | None = None

    @functools.cached_property
    def scoring_lengths(self) -> torch.Tensor:
        """Nonempty rows for DeepGEMM scheduling. Selection uses the true lengths."""
        return self.lengths.clamp_min(1)

    @classmethod
    def for_decode(
        cls,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        causal_lens: torch.Tensor,
        *,
        page_size: int,
        query_group_size: int,
    ) -> DSAIndexCandidatePages:
        """Compact complete request groups with a visible length per query row."""
        if (
            local_page_table.ndim != 2
            or not all(local_page_table.shape)
            or query_requests.ndim != 1
            or query_requests.shape != causal_lens.shape
            or page_size <= 0
        ):
            raise ValueError("Invalid page table or query rows for KVP decode")
        pages, positions, lengths = compact_index_pages(
            local_page_table,
            query_requests.contiguous(),
            causal_lens.contiguous(),
            page_size,
            query_group_size=query_group_size,
        )
        return cls(
            None,
            pages,
            positions,
            lengths,
            query_group_size,
        )

    def rows(self, start: int, end: int) -> DSAIndexCandidatePages:
        """Views of rows ``[start, end)``, for a query tile of the planned rows."""
        if start == 0 and end == self.pages.shape[0]:
            return self
        group = self.query_group_size
        return DSAIndexCandidatePages(
            self.kernel,
            self.pages[start:end],
            self.positions[start:end],
            self.lengths[start:end],
            group if start % group == 0 and end % group == 0 else 1,
            None if self.overflow is None else self.overflow[start:end],
        )


def _check_index_candidate_inputs(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    causal_lens: torch.Tensor,
) -> None:
    if q.ndim != 3 or weights.shape != q.shape[:2]:
        raise ValueError("Index queries and per-head weights must match")
    if index_k_cache.dtype != torch.uint8:
        raise TypeError(
            "DSA index candidates require fp8_scaled or mxfp4 Index-K storage"
        )
    if query_requests.shape != (q.shape[0],) or causal_lens.shape != (q.shape[0],):
        raise ValueError("Index candidate rows must match queries")
    if not local_page_table.shape[0] or not local_page_table.shape[1]:
        raise ValueError("Index candidates require a nonempty page table")


def _select_index_candidates_kernel(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    page_size: int,
    solution: str | None,
    index_k_format: str | None = None,
) -> tuple[SelectedKernel, KernelSpec]:
    kernel = select_kernel(
        "attention",
        "dsa_index_candidates",
        _index_query_signature(q.dtype, weights.dtype),
        traits={
            "logits_dtype": logits_dtype,
            "index_heads": q.shape[1],
            "head_dim": _index_query_head_dim(q),
            "page_size": page_size,
            **_index_k_plane_traits(
                index_k_cache, _index_query_head_dim(q), index_k_format
            ),
        },
        solution=solution,
    )

    return kernel, _check_logits_dtype(kernel, logits_dtype)


def _index_k_format_kwargs(index_k_format: str | None) -> dict:
    """The ``index_k_format`` kwarg for a selected leaf, or nothing: only
    mxfp4 leaves take it, as the dtype of their uint8 plane does not say."""
    return {"index_k_format": "mxfp4"} if index_k_format == "mxfp4" else {}


def dsa_index_candidates_accepts_pages(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    page_size: int,
    solution: str | None = None,
    index_k_format: str | None = None,
) -> bool:
    """Whether the leaf :func:`dsa_index_candidates` selects for these inputs
    scores pages from :func:`plan_dsa_index_candidates`.

    Such a leaf (``INDEX_CANDIDATE_PAGES_FEATURE``) sizes its logits by the
    planned pages' width, so a caller may tile rows by pages planned narrower
    than the table. Any other leaf compacts, and sizes its logits by, the
    whole table on every call. Host-only: one cached kernel selection.
    """
    _, spec = _select_index_candidates_kernel(
        q,
        weights,
        index_k_cache,
        page_size=page_size,
        logits_dtype=logits_dtype,
        solution=solution,
        index_k_format=index_k_format,
    )
    return INDEX_CANDIDATE_PAGES_FEATURE in spec.features


def plan_dsa_index_candidates(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    query_group_size: int | None,
    logits_dtype: torch.dtype,
    page_size: int,
    solution: str | None = None,
    columns: int | None = None,
    index_k_format: str | None = None,
) -> DSAIndexCandidatePages | None:
    """Compact owned pages once for rows scored by several candidate calls.

    Selects the leaf :func:`dsa_index_candidates` selects for these inputs;
    ``q``, ``weights`` and ``index_k_cache`` only supply its signature and
    traits, so any layer's tensors of the same geometry plan for every layer.
    Returns ``None`` when that leaf does not declare
    ``INDEX_CANDIDATE_PAGES_FEATURE`` (it compacts per call) or there are no
    rows. ``query_group_size`` describes consecutive verify rows of each
    request and enables reuse of the scoring schedule across layers.
    ``None`` describes arbitrary prefill rows planned per tile.
    The pages are fixed-shape device tensors derived from
    ``local_page_table`` and ``causal_lens``, so a captured plan refreshes
    them from those buffers on replay.

    ``columns`` (at most the table's width) plans ``[rows, columns]`` pages
    instead of the table's width, and the leaf's logits shrink with them.
    The caller passes an upper bound of every row's owned pages; a row past
    it keeps its first ``columns`` pages, scores only those, and reports the
    rest in the result's ``overflow``. ``None`` plans the table's width.
    """
    _check_index_candidate_inputs(
        q, weights, index_k_cache, local_page_table, query_requests, causal_lens
    )
    if columns is not None and not 0 < columns <= local_page_table.shape[1]:
        raise ValueError(
            f"index candidate pages of {columns} columns do not fit a table of "
            f"{local_page_table.shape[1]} columns"
        )
    if not q.shape[0]:
        return None
    _, spec = _select_index_candidates_kernel(
        q,
        weights,
        index_k_cache,
        page_size=page_size,
        logits_dtype=logits_dtype,
        solution=solution,
        index_k_format=index_k_format,
    )
    if INDEX_CANDIDATE_PAGES_FEATURE not in spec.features:
        return None
    group = 1 if query_group_size is None else query_group_size
    overflow = (
        None
        if columns is None
        else torch.empty(
            (q.shape[0],), device=local_page_table.device, dtype=torch.int32
        )
    )
    pages, positions, lengths = compact_index_pages(
        local_page_table,
        query_requests.contiguous(),
        causal_lens.contiguous(),
        page_size,
        query_group_size=group,
        columns=columns,
        overflow=overflow,
    )
    return DSAIndexCandidatePages(
        spec.name,
        pages,
        positions,
        lengths,
        group,
        overflow,
    )


def _check_folded_query_kernel(
    q: torch.Tensor,
    q_scales: torch.Tensor | None,
    kernel: SelectedKernel,
    spec: KernelSpec,
) -> None:
    # Any other kernel would requantize the already quantized queries.
    if (
        q.dtype == torch.float8_e4m3fn
        and q_scales is None
        and "folded_query_weights" not in spec.features
    ):
        raise ValueError(
            f"{kernel.name} does not take FP8 queries with scales folded into "
            "the weights; pass their per-head scales"
        )


def _check_index_candidate_pages(
    pages: DSAIndexCandidatePages, *, rows: int, columns: int
) -> None:
    # Full-width pages match the table; narrower ones (with overflow) fit inside it.
    width = pages.pages.shape[-1]
    if (
        pages.pages.shape[0] != rows
        or pages.positions.shape != pages.pages.shape
        or pages.lengths.shape[0] != rows
        or (width != columns if pages.overflow is None else width > columns)
    ):
        raise ValueError(
            "index candidate pages cover "
            f"{pages.pages.shape[0]} x {width} rows x columns, "
            f"the call has {rows} x {columns}"
        )


def _index_candidate_pages_kwargs(
    spec: KernelSpec, pages: DSAIndexCandidatePages | None
) -> dict:
    """The ``pages`` kwarg for a selected candidate leaf, or nothing.

    Pages planned for another leaf are refused. A leaf without
    ``INDEX_CANDIDATE_PAGES_FEATURE`` compacts the table itself; the decision
    is the registration's, read here, never a signature probe.
    """
    if pages is None:
        return {}
    if pages.kernel is not None and pages.kernel != spec.name:
        raise ValueError(
            f"index candidate pages were planned for {pages.kernel!r}, but "
            f"{spec.name!r} was selected"
        )
    if INDEX_CANDIDATE_PAGES_FEATURE not in spec.features:
        return {}
    return {"pages": pages}


def dsa_index_candidates(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    page_size: int,
    topk: int,
    softmax_scale: float,
    initial_tokens: int,
    local_tokens: int,
    solution: str | None,
    pages: DSAIndexCandidatePages | None = None,
    q_scales: torch.Tensor | None = None,
    query_group_size: int | None = None,
    scores_out: torch.Tensor | None = None,
    index_k_format: str | None = None,
    plan: DSAIndexCandidatePlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a query tile against owned Index-K pages and select local candidates.

    ``logits_dtype`` selects FP32 or BF16 head reduction and score storage.
    Query rows carry request IDs and global causal lengths. Page-table columns
    retain global request order; absent pages are -1. Windows are measured in
    global token positions. Returns global logical offsets and scores in the
    logits dtype unless the caller requests an FP32 output. Invalid candidates
    use (-1, -inf), mandatory candidates use +inf scores.
    ``solution=None`` selects the best supported kernel, or force a solution.
    ``plan`` supplies the scorer, schedule and compact pages for a decode tile.
    Without a plan, ``pages`` may be a slice returned by
    :func:`plan_dsa_index_candidates` for the same table and causal lengths.
    ``query_group_size`` consecutive rows belong to one request in causal order.
    Omit it to use the group size of the compact pages, or 1 without pages.
    ``scores_out`` (FP32 or the logits dtype, ``[rows, topk]`` with contiguous
    rows) receives the scores, -inf for every invalid (-1) offset and NaN
    score. The offsets then come back as their own contiguous matrix.
    ``q_scales`` are FP32 per-head scales for FP8 queries, or int32 UE8M0
    scale words for mxfp4 (uint8) ones. FP8 queries without scales carry them
    folded into ``weights`` with ``softmax_scale`` 1, as
    ``quantize_index_query_weights`` and the decode front write them; a
    kernel taking them declares ``folded_query_weights``
    (:func:`dsa_decode_index_candidates_take_folded_fp8`). ``index_k_format``
    names the plane's format; None reads ``fp8_scaled`` or ``bf16`` off its
    dtype, so an ``mxfp4`` plane must be named.
    The caller validates that topk is a positive power of two during setup.
    """
    if scores_out is not None and (
        scores_out.shape != (q.shape[0], topk)
        or scores_out.dtype not in (torch.float32, logits_dtype)
        or scores_out.device != q.device
        or scores_out.stride(1) != 1
    ):
        raise ValueError(
            "candidate scores need an FP32 [rows, topk] output "
            "or one matching the logits dtype, on the query device"
        )
    _check_index_candidate_inputs(
        q, weights, index_k_cache, local_page_table, query_requests, causal_lens
    )
    # FP8 queries take FP32 per-head scales; mxfp4 (uint8) ones int32 scale words.
    scale_dtypes = {torch.float8_e4m3fn: torch.float32, torch.uint8: torch.int32}
    if q_scales is not None:
        if (
            scale_dtypes.get(q.dtype) != q_scales.dtype
            or q_scales.shape != q.shape[:2]
            or q_scales.device != q.device
        ):
            raise ValueError(
                "FP8 or mxfp4 candidate queries require matching per-head scales"
            )
    elif q.dtype == torch.uint8 or (
        q.dtype == torch.float8_e4m3fn and softmax_scale != 1.0
    ):
        raise ValueError(
            "quantized candidate queries require explicit per-head scales, or FP8 "
            "ones scales folded into the weights with softmax_scale 1"
        )
    query_requests = query_requests.contiguous()
    causal_lens = causal_lens.contiguous()
    if initial_tokens < 0 or local_tokens < 0 or initial_tokens + local_tokens > topk:
        raise ValueError("Forced windows must fit in topk")
    if plan is not None:
        if not isinstance(plan, DSAIndexCandidatePlan) or plan.kernel_plan.mode not in (
            "dsa_decode_index_candidates",
            "dsa_index_candidates",
        ):
            raise TypeError("Expected a KVP candidate plan")
        if pages is not None:
            raise ValueError("A KVP candidate plan already includes its pages")
        pages = plan.pages
    if pages is not None:
        _check_index_candidate_pages(
            pages, rows=q.shape[0], columns=local_page_table.shape[1]
        )
        if query_group_size is not None and query_group_size != pages.query_group_size:
            raise ValueError(
                "candidate pages were planned for another query group size"
            )
        query_group_size = pages.query_group_size
    elif query_group_size is None:
        query_group_size = 1
    if query_group_size < 1:
        raise ValueError("candidate query group size must be positive")
    if plan is not None:
        binding = plan.kernel_plan
        decode = binding.mode == "dsa_decode_index_candidates"
        signature = (
            format_signature(q=_index_query_format(q.dtype))
            if decode
            else _index_query_signature(q.dtype, weights.dtype)
        )
        binding.validate(
            "attention",
            binding.mode,
            signature,
            traits=_candidate_geometry(
                q,
                index_k_cache,
                page_size,
                topk,
                query_group_size,
                logits_dtype,
                index_k_format,
            ),
            features=None,
            solution=solution,
            override=None,
        )
    if not q.shape[0]:
        return (
            torch.empty((0, topk), device=q.device, dtype=torch.int32),
            (
                torch.empty((0, topk), device=q.device, dtype=logits_dtype)
                if scores_out is None
                else scores_out
            ),
        )
    if plan is None:
        kernel, spec = _select_index_candidates_kernel(
            q,
            weights,
            index_k_cache,
            page_size=page_size,
            logits_dtype=logits_dtype,
            solution=solution,
            index_k_format=index_k_format,
        )
        _check_folded_query_kernel(q, q_scales, kernel, spec)
    else:
        kernel, spec = binding.kernel, binding.spec
        _check_folded_query_kernel(q, q_scales, kernel, spec)
        if decode:
            if initial_tokens or local_tokens:
                raise ValueError(
                    "Decode candidates cannot force initial or local tokens"
                )
            if (
                not index_k_cache.is_contiguous()
                or page_size <= 0
                or index_k_cache.shape[0] % page_size
            ):
                raise ValueError("KVP decode requires whole contiguous packed pages")
            if causal_lens.dtype != torch.int32:
                raise ValueError("KVP decode requires int32 lengths")
            if index_k_format == "mxfp4":
                if q.dtype != torch.uint8:
                    raise ValueError("MXFP4 candidates require packed queries")
            elif q_scales is not None and q.dtype != torch.float8_e4m3fn:
                raise ValueError("FP8 decode candidates take scales with E4M3 queries")
            with kernel_scope(
                "attention", binding.mode, q.dtype, kernel_name=kernel.name
            ):
                return kernel(
                    q,
                    weights,
                    index_k_cache,
                    pages,
                    row_lengths=causal_lens,
                    query_group_size=query_group_size,
                    page_size=page_size,
                    topk=topk,
                    softmax_scale=softmax_scale,
                    scores_out=scores_out,
                    logits_dtype=logits_dtype,
                    q_scales=q_scales,
                    **(
                        {"schedule": plan.schedule} if plan.schedule is not None else {}
                    ),
                )
    pages_kwargs = _index_candidate_pages_kwargs(spec, pages)
    writes_scores = (
        scores_out is not None and INDEX_CANDIDATE_SCORES_OUT_FEATURE in spec.features
    )
    with kernel_scope(
        "attention", "dsa_index_candidates", q.dtype, kernel_name=kernel.name
    ):
        offsets, scores = kernel(
            q,
            weights,
            index_k_cache,
            local_page_table,
            query_requests,
            causal_lens,
            page_size=page_size,
            topk=topk,
            softmax_scale=softmax_scale,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            **pages_kwargs,
            **(
                {"schedule": plan.schedule}
                if plan is not None and plan.schedule is not None
                else {}
            ),
            logits_dtype=logits_dtype,
            query_group_size=query_group_size,
            **({"q_scales": q_scales} if q_scales is not None else {}),
            **({"scores_out": scores_out} if writes_scores else {}),
            **_index_k_format_kwargs(index_k_format),
        )
    if scores_out is None or writes_scores:
        return offsets, scores
    torch.where(
        (offsets >= 0) & (scores == scores),
        scores,
        scores.new_full((), -float("inf")),
        out=scores_out,
    )
    return offsets.contiguous(), scores_out


def dsa_merge_candidates(
    records: torch.Tensor, *, topk: int, solution: str | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select a global top-k from every KVP rank's gathered candidates.

    Args:
        records: Rank-major int32 ``[ranks, rows, candidates, 2]`` offset and
            FP32 score pairs, or uint8 rows of int32 offsets then BF16 scores.
        topk: Entries selected per row.
        solution: None selects the best supported kernel; a name forces one.

    Returns:
        Int32 ``[rows, topk]`` global offsets, the valid ones first and ``-1``
        after, and int32 ``[rows]`` valid counts. Candidates with a negative
        offset, a NaN or a ``-inf`` score are invalid; ``+inf`` marks a
        mandatory one. Identical ``records`` give identical outputs, ties
        included, as every KVP rank merges the same records; which tied
        candidates are kept and the order of the valid offsets depend on
        the solution.
    """
    kernel = select_kernel(
        "attention",
        "dsa_merge_candidates",
        attention_format_signature(records=records),
        # Leaves gate on the sizes through their problem filters.
        traits={
            "topk": topk,
            "ranks": int(records.shape[0]),
            "candidates": candidate_record_width(records),
        },
        solution=solution,
    )
    with kernel_scope(
        "attention", "dsa_merge_candidates", records.dtype, kernel_name=kernel.name
    ):
        return kernel(records, topk=topk)


def dsa_select_owned_candidates_supported(
    *,
    ranks: int,
    rows: int,
    topk: int,
    rank_stride: int,
    score_dtype: torch.dtype,
    solution: str | None = None,
) -> bool:
    """Whether :func:`dsa_select_owned_candidates` serves gathered scores of
    ``ranks`` ranks' ``rows`` rows of ``topk`` candidates, ``rank_stride``
    elements apart, in ``score_dtype``.

    Host values only, so every rank of a KVP group decides alike before the
    scores are gathered: the selection the launch makes for these sizes.
    Sizes no leaf takes, and platforms without one, keep
    :func:`dsa_merge_candidates`. ``solution`` as for the launch.
    """
    return _selects(
        "dsa_select_owned_candidates",
        format_signature(scores=dense_tensor_format(score_dtype)),
        _owned_selection_traits(
            ranks=ranks, rows=rows, topk=topk, rank_stride=rank_stride
        ),
        solution,
    )


def _owned_selection_traits(
    *, ranks: int, rows: int, topk: int, rank_stride: int
) -> dict:
    """:func:`dsa_select_owned_candidates`' selection traits: its sizes,
    which its leaves' ``problem_filter`` checks."""
    return {
        "ranks": int(ranks),
        "rows": int(rows),
        "topk": int(topk),
        "rank_stride": int(rank_stride),
    }


def dsa_select_owned_candidates(
    scores: torch.Tensor,
    positions: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    *,
    rank: int,
    topk: int,
    page_size: int,
    solution: str | None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This KVP rank's share of a global top-k, from every rank's gathered
    candidate scores, as local cache slots.

    The selection is :func:`dsa_merge_candidates`' over candidates with
    these scores, restricted to this rank's candidates, whose positions only
    this rank holds: a rank selects its own share of the same global top-k
    the other ranks select theirs of, so no positions are exchanged.

    Args:
        scores: BF16 or FP32 ``[ranks, rows, candidates]``, every rank's
            ``dsa_index_candidates`` scores (invalid ones ``-inf``) in the
            all-gather's rank-major layout, rows contiguous; the rank stride
            may be wider.
        positions: Int32 ``[rows, candidates]`` logical positions of this
            rank's candidates, rows contiguous.
        local_page_table: Int32 ``[requests, pages]`` local pages of this
            rank (``-1`` where not owned), rows contiguous.
        query_requests: Int32 ``[rows]`` request of every row.
        rank: This rank's index in ``scores``.
        topk: Entries selected per row over all ranks.
        page_size: Tokens per page of ``local_page_table``.
        solution: None selects the best supported kernel; a name forces one.
        out: Optional contiguous int32 ``[rows, topk]`` output.
        lens_out: Optional int32 ``[rows]`` output.

    Returns:
        Int32 ``[rows, topk]`` local slots of this rank's selected candidates
        in candidate order, ``-1`` after, and int32 ``[rows]`` counts. Ties
        at the k-th score go to the ranks in order, and within a rank in
        candidate order, so the ranks' shares partition one selection.
    """
    if scores.dim() != 3:
        raise ValueError(
            "dsa_select_owned_candidates takes rank-major scores "
            f"[ranks, rows, candidates], got {tuple(scores.shape)}"
        )
    kernel = select_kernel(
        "attention",
        "dsa_select_owned_candidates",
        attention_format_signature(scores=scores),
        traits=_owned_selection_traits(
            ranks=scores.shape[0],
            rows=scores.shape[1],
            topk=topk,
            rank_stride=scores.stride(0),
        ),
        solution=solution,
    )
    with kernel_scope(
        "attention",
        "dsa_select_owned_candidates",
        scores.dtype,
        kernel_name=kernel.name,
    ):
        return kernel(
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


def _owned_topm_traits(*, ranks: int, topk: int, sent: int) -> dict:
    """:func:`dsa_send_owned_topm` and :func:`dsa_select_owned_topm`'s
    selection traits, which their leaves' ``problem_filter`` checks."""
    return {"ranks": int(ranks), "topk": int(topk), "sent": int(sent)}


def dsa_select_owned_topm_supported(
    *,
    ranks: int,
    topk: int,
    sent: int,
    score_dtype: torch.dtype,
    solution: str | None,
) -> bool:
    """Whether :func:`dsa_send_owned_topm` and :func:`dsa_select_owned_topm`
    serve ``ranks`` ranks' top-``topk`` from each rank's best ``sent`` scores
    in ``score_dtype``.

    Host values only, so every rank of a KVP group decides alike before any
    score is gathered. ``solution`` as for the launches.
    """
    signature = format_signature(scores=dense_tensor_format(score_dtype))
    traits = _owned_topm_traits(ranks=ranks, topk=topk, sent=sent)
    return _selects("dsa_send_owned_topm", signature, traits, solution) and _selects(
        "dsa_select_owned_topm", signature, traits, solution
    )


def dsa_send_owned_topm(
    scores: torch.Tensor,
    *,
    ranks: int,
    out: torch.Tensor,
    solution: str | None,
) -> torch.Tensor:
    """Each row's best ``out.shape[1]`` of this rank's candidate scores, the
    part of them :func:`dsa_select_owned_topm` gathers from every rank.

    Args:
        scores: FP32 ``[rows, topk]`` this rank's ``dsa_index_candidates``
            scores (invalid ones ``-inf``), rows contiguous.
        ranks: Ranks of the KVP group the selection spans.
        out: FP32 ``[rows, sent]``, rows contiguous: the row's largest live
            scores in no particular order (at a tie at the cut, as many as
            fit), ``-inf`` after; NaN and ``-inf`` scores are not live.
        solution: None selects the best supported kernel; a name forces one.

    Returns:
        ``out``.
    """
    rows, topk = scores.shape
    kernel = select_kernel(
        "attention",
        "dsa_send_owned_topm",
        attention_format_signature(scores=scores),
        traits=_owned_topm_traits(ranks=ranks, topk=topk, sent=out.shape[1]),
        solution=solution,
    )
    with kernel_scope(
        "attention", "dsa_send_owned_topm", scores.dtype, kernel_name=kernel.name
    ):
        return kernel(scores, out=out)


def dsa_select_owned_topm(
    gathered: torch.Tensor,
    peers: torch.Tensor,
    positions: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    *,
    rank: int,
    topk: int,
    page_size: int,
    solution: str | None,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`dsa_select_owned_candidates`' result, bit for bit, from every
    rank's best scores (:func:`dsa_send_owned_topm`) instead of all of them.

    A rank whose best scores cannot vouch for the rest of its candidates (it
    sent as many live ones as fit, all at or above the gathered union's k-th)
    is read in full from its memory, so the selection stays exact.

    Args:
        gathered: FP32 ``[ranks, rows, sent]`` every rank's best scores in the
            all-gather's rank-major layout, rows contiguous; the rank stride
            may be wider.
        peers: Int64 ``[ranks]`` device address of every rank's FP32
            ``[rows, topk]`` candidate scores (rows ``topk`` scores apart),
            this rank's own included, readable from this rank until the group
            passes a collective every rank enters after this call.
        positions: Int32 ``[rows, topk]`` logical positions of this rank's
            candidates, rows contiguous.
        local_page_table: Int32 ``[requests, pages]`` local pages of this
            rank (``-1`` where not owned), rows contiguous.
        query_requests: Int32 ``[rows]`` request of every row.
        rank: This rank's index in ``gathered``.
        topk: Entries selected per row over all ranks.
        page_size: Tokens per page of ``local_page_table``.
        solution: None selects the best supported kernel; a name forces one.
        out: Contiguous int32 ``[rows, topk]`` output.
        lens_out: Contiguous int32 ``[rows]`` output.

    Returns:
        ``(out, lens_out)`` as :func:`dsa_select_owned_candidates` returns them.
    """
    kernel = select_kernel(
        "attention",
        "dsa_select_owned_topm",
        attention_format_signature(scores=gathered),
        traits=_owned_topm_traits(
            ranks=gathered.shape[0], topk=topk, sent=gathered.shape[2]
        ),
        solution=solution,
    )
    with kernel_scope(
        "attention", "dsa_select_owned_topm", gathered.dtype, kernel_name=kernel.name
    ):
        return kernel(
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


@dataclass(frozen=True)
class ScheduledIndexCandidates:
    """A registered candidate scorer with a provider-specific schedule builder."""

    plan: Callable
    score: Callable

    def __call__(self, *args, **kwargs):
        return self.score(*args, **kwargs)


def _candidate_geometry(
    q: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_size: int,
    topk: int,
    group: int,
    logits_dtype: torch.dtype,
    index_k_format: str | None,
) -> dict:
    if group < 1 or q.shape[0] % group:
        raise ValueError("KVP decode rows must match complete query groups")
    head_dim = _index_query_head_dim(q)
    return dict(
        requests=q.shape[0] // group,
        index_heads=q.shape[1],
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        query_group_size=group,
        logits_dtype=logits_dtype,
        **_index_k_plane_traits(index_k_cache, head_dim, index_k_format),
    )


def dsa_decode_index_candidates_take_folded_fp8(
    index_k_cache: torch.Tensor,
    *,
    index_heads: int,
    head_dim: int,
    page_size: int,
    topk: int,
    query_group_size: int,
    logits_dtype: torch.dtype,
    index_k_format: str,
) -> bool:
    """Whether the KVP decode candidates over this plane take FP8 E4M3 index
    queries whose scales are folded into the head weights (``softmax_scale``
    1, no ``q_scales``), as the decode front writes them.

    Args:
        index_k_cache: The rank's Index-K plane.
        index_heads: Index query heads.
        head_dim: Index query head width.
        page_size: Index-K page size.
        topk: Candidates a row keeps.
        query_group_size: Consecutive rows of one request.
        logits_dtype: Score dtype.
        index_k_format: The plane's format.

    Returns:
        True when the decode selection for such queries picks a kernel
        declaring ``folded_query_weights``.
    """
    traits = dict(
        requests=1,
        index_heads=index_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        query_group_size=query_group_size,
        logits_dtype=logits_dtype,
        **_index_k_plane_traits(index_k_cache, head_dim, index_k_format),
    )
    try:
        kernel = select_kernel(
            "attention",
            "dsa_decode_index_candidates",
            format_signature(q=dense_tensor_format(torch.float8_e4m3fn)),
            traits=traits,
        )
        spec = _check_logits_dtype(kernel, logits_dtype)
    except NoKernelFoundError:
        return False
    return "folded_query_weights" in spec.features


def plan_dsa_decode_index_candidates(
    q: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    pages: DSAIndexCandidatePages,
    *,
    page_size: int,
    topk: int,
    logits_dtype: torch.dtype,
    index_k_format: str | None,
    solution: str | None = None,
) -> DSAIndexCandidatePlan:
    """Select one candidate scorer and prepare its schedule for these rows.

    The query and cache describe the layer geometry. The returned plan holds
    the same page view used to build the schedule, shared by all scoring layers.
    An unsupported decode shape selects the general candidate implementation.
    """
    group = pages.query_group_size
    if (
        q.ndim != 3
        or weights.shape != q.shape[:2]
        or pages.lengths.shape != (q.shape[0], 1)
        or pages.pages.ndim != 2
        or pages.pages.shape[0] != q.shape[0]
        or pages.positions.shape != pages.pages.shape
    ):
        raise ValueError("KVP decode rows must match complete query groups")
    traits = _candidate_geometry(
        q,
        index_k_cache,
        page_size,
        topk,
        group,
        logits_dtype,
        index_k_format,
    )
    signature = format_signature(q=_index_query_format(q.dtype))
    mode = "dsa_decode_index_candidates"
    try:
        kernel = select_kernel(
            "attention",
            mode,
            signature,
            traits=traits,
            solution=solution,
        )
    except NoKernelFoundError:
        if (
            solution is not None
            or resolve_kernel_override("attention", mode, None) is not None
        ):
            raise
        mode = "dsa_index_candidates"
        signature = _index_query_signature(q.dtype, weights.dtype)
        kernel = select_kernel("attention", mode, signature, traits=traits)
    spec = _check_logits_dtype(kernel, logits_dtype)
    binding = KernelPlan(
        "attention",
        mode,
        signature,
        tuple(traits.items()),
        spec,
        kernel,
    )
    schedule = None
    if isinstance(kernel.impl, ScheduledIndexCandidates):
        schedule = kernel.impl.plan(pages, page_size=page_size)
    return DSAIndexCandidatePlan(binding, pages, schedule)


def plan_dsa_topk(
    *,
    logits_dtype: torch.dtype,
    mode: str,
    index_heads: int,
    head_dim: int,
    topk: int,
    page_size: int,
    q_dtype: torch.dtype,
    weights_dtype: torch.dtype,
    index_k_format: str,
    slot_order: str,
    forced_initial_local: bool,
    q_lens: frozenset[int],
    workspace_rows: bool,
) -> KernelPlan:
    """Bind a batch-invariant indexer using static model/cache geometry.

    Pass the result to dsa_plan for decode or dsa_prefill_topk for prefill.
    q_lens is the supported decode width domain. Prefill uses an empty domain.
    workspace_rows requires prefill support for gathered index keys in addition
    to a paged plane. Request counts and history lengths never choose a provider.
    """
    if mode not in ("dsa_prefill_topk", "dsa_decode_topk"):
        raise ValueError(f"Unsupported DSA top-k mode: {mode}")
    if (mode == "dsa_decode_topk") != bool(q_lens):
        raise ValueError("Only decode top-k requires a nonempty q_lens domain")
    features = {"batch_invariant"}
    if forced_initial_local:
        features.add("forced_initial_local")
    if workspace_rows:
        if mode != "dsa_prefill_topk":
            raise ValueError("Workspace rows are a prefill top-k input")
        features.add(INDEX_K_WORKSPACE_ROWS_FEATURE)
    traits = dict(
        logits_dtype=logits_dtype,
        index_heads=index_heads,
        head_dim=head_dim,
        topk=topk,
        page_size=page_size,
        index_k_format=index_k_format,
        index_k_layout="packed",
        slot_order=slot_order,
    )
    if q_lens:
        traits["q_len"] = q_lens
        traits["deterministic_logits_dtype"] = logits_dtype
    return KernelPlan.select(
        "attention",
        mode,
        format_signature(
            q=dense_tensor_format(q_dtype), weights=dense_tensor_format(weights_dtype)
        ),
        features=frozenset(features),
        static_traits=traits,
        variable_traits=frozenset(
            {"tokens", "batch_size", "max_pages", "workspace_rows"}
        ),
        declared_traits=frozenset({"logits_dtype"})
        | (frozenset({"slot_order"}) if slot_order == "sorted" else frozenset()),
        solution=None,
        ignore_layout=False,
    )


def dsa_prefill_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    topk: int,
    softmax_scale: float,
    batch_invariant: bool,
    index_k_cache: torch.Tensor | None = None,
    page_size: int | None = None,
    index_k_fp8: torch.Tensor | None = None,
    index_k_scale: torch.Tensor | None = None,
    index_k_bf16: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    max_logits_bytes: int | None = None,
    candidate_lens_cpu: torch.Tensor | None = None,
    row_starts_cpu: torch.Tensor | None = None,
    initial_tokens: int = 0,
    local_tokens: int = 0,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    slot_order: str,
    override: str | None = None,
    solution: str | None = None,
    kernel_plan: KernelPlan | None = None,
    index_k_format: str | None = None,
    required_features: frozenset[str] = frozenset(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute DSA prefill top-k over packed workspace rows.

    Args:
        logits_dtype: FP32 or BF16 head-weight reduction and score storage.
        q: BF16 or FP8 E4M3 indexer query with shape
            [tokens, index_heads, head_dim], or mxfp4 uint8 E2M1 codes
            [tokens, index_heads, head_dim / 2] (``MXFP4_INDEX_QUERY_FORMAT``)
            for an ``mxfp4`` plane. FP8 and mxfp4 queries require q_scales.
        weights: Per-token/head weights with shape [tokens, index_heads],
            FP32 or raw BF16 (implementations upcast on the fly).
        kv_workspace_slots: Global KV slot for each workspace row, shape
            [workspace_rows].
        row_starts: Inclusive workspace-row start per query token, shape [tokens].
        row_ends: Exclusive workspace-row end per query token, shape [tokens].
        topk: Number of workspace candidates to select.
        softmax_scale: Score scale. Each candidate score is exactly
            ``softmax_scale * sum_h(weights[h] * relu(dot(dequant(q[h]), dequant(k))))``.
            BF16 queries are already in their compute representation.
        batch_invariant: Require the selection to be a function of each
            token's own row only: equal scores resolve toward the lowest
            candidate, whatever else the batch holds. Only implementations
            declaring the ``batch_invariant`` feature are eligible.
        index_k_cache: Index-K plane, used with kv_workspace_slots to resolve
            workspace rows inside the selected implementation. Its dtype
            selects the ``index_k_format`` trait unless ``index_k_format``
            names it: uint8 is FP8 with scales (``"fp8_scaled"``, packed or
            page-planar; page-planar caches may have a padded outer page
            stride), bfloat16 is the unquantized ``[slots, head_dim]`` plane
            (``"bf16"``, packed). A named ``"mxfp4"`` uint8 plane holds
            page-planar 68-byte rows of E2M1 codes and UE8M0 scales. The index keys
            come either as this plane or as rows in workspace-row order
            (below), exactly one of the two.
        page_size: KV cache page size for index_k_cache. Passed to selection
            as the ``page_size`` trait whenever given, rows or plane: a leaf
            pinned to a page size is not selected without it.
        index_k_fp8: FP8 index-K rows already in workspace-row order
            (``[workspace_rows, head_dim]`` uint8 or float8_e4m3fn, the
            gathered form of an ``fp8_scaled`` plane). Must be provided
            together with index_k_scale and instead of index_k_cache.
        index_k_scale: FP8 index-K scales already in workspace-row order
            (``[workspace_rows, head_dim / 128]`` fp32). Must be provided
            together with index_k_fp8.
        index_k_bf16: bf16 index-K rows already in workspace-row order
            (``[workspace_rows, head_dim]``, the gathered form of a ``bf16``
            plane), instead of index_k_cache and of the FP8 pair. Rows in
            workspace-row order, of either format, select only leaves
            declaring ``INDEX_K_WORKSPACE_ROWS_FEATURE`` for the matching
            ``index_k_format`` and reach only such a leaf, as the
            ``index_k_fp8`` + ``index_k_scale`` or ``index_k_bf16`` keyword
            (:func:`select_dsa_prefill_topk_for_rows` probes the selection).
        q_scales: Optional positive FP32 scale per token/head for FP8 queries,
            defining ``dequant(q[token, head]) = q[token, head].float() *
            q_scales[token, head]``; for mxfp4 queries, int32
            [tokens, index_heads] words of each head's four UE8M0 scales.
        max_logits_bytes: Optional temporary logits memory cap.
        candidate_lens_cpu: Optional CPU mirror of ``row_ends - row_starts``,
            handed to every implementation registered with the
            ``candidate_lens_cpu`` feature (DeepGEMM sizes its chunk launches
            from it without synchronizing the CUDA stream); implementations
            without the feature never see it.
        row_starts_cpu: Optional int32 or int64 CPU mirror of ``row_starts``, shape
            [tokens]. None supplies no mirror and leaves selection unchanged.
            Supplying it requires the ``row_starts_cpu`` feature, including
            for overrides and saved plans; the selected leaf receives it
            unchanged. The caller must keep its values equal to row_starts
            for this invocation; equality is not checked to avoid a device
            synchronization. Strided CPU mirrors are accepted.
        out: Optional contiguous int32 output buffer on q's device with shape
            [tokens, topk].
        lens_out: Optional contiguous int32 output buffer on q's device with
            shape [tokens].
        slot_order: The order the leaf emits each row's selection in, one of
            ``SLOT_ORDERS``: ``"selection"`` (the leaf's own layout and tie
            order; every leaf) or ``"sorted"`` (ascending position order; only
            leaves declaring the ``slot_order`` trait, which receive it as a
            keyword -- the sparse core then reduces in that order). Required
            keyword.
        override: Optional exact kernel override name.
        kernel_plan: Optional initialization-time provider, validated without reselection.
        solution: Optional kernel solution to force through normal selection.
        index_k_format: The plane's format: ``"fp8_scaled"``, ``"bf16"`` or
            ``"mxfp4"``. None reads it off ``index_k_cache``'s dtype as above;
            an ``mxfp4`` plane, uint8 too, must be named.
        required_features: Registry features the leaf must declare besides
            those that the inputs need, such as
            ``FLASHINFER_TIE_ORDER_FEATURE``. No leaf with them is an error.

    Implementations may accept a strided outer weight dimension, including the
    fused model projection view. q, kv_workspace_slots, row_starts, and row_ends
    must be contiguous on q's device. index_k_cache may be a contiguous packed
    slot matrix or a page-planar matrix with contiguous bytes within each page.
    kv_workspace_slots must be int64; row_starts and row_ends must be int32.

    Returns:
        Request-relative positions and valid counts. Position ``p`` in row
        ``i`` selects ``kv_workspace_slots[row_starts[i] + p]``. Invalid
        entries are -1.
    """
    if candidate_lens_cpu is not None and (
        candidate_lens_cpu.device.type != "cpu"
        or candidate_lens_cpu.shape != (q.shape[0],)
    ):
        raise ValueError(
            "candidate_lens_cpu must be a CPU tensor with shape "
            f"{(q.shape[0],)}, got device={candidate_lens_cpu.device}, "
            f"shape={tuple(candidate_lens_cpu.shape)}"
        )
    if row_starts_cpu is not None and (
        row_starts_cpu.device.type != "cpu"
        or row_starts_cpu.dtype not in (torch.int32, torch.int64)
        or row_starts_cpu.shape != (q.shape[0],)
    ):
        raise ValueError(
            "row_starts_cpu must be an int32 or int64 CPU tensor with shape "
            f"{(q.shape[0],)}, got device={row_starts_cpu.device}, "
            f"dtype={row_starts_cpu.dtype}, shape={tuple(row_starts_cpu.shape)}"
        )
    if out is not None and out.shape != (q.shape[0], int(topk)):
        raise ValueError(
            f"out must have shape {(q.shape[0], int(topk))}, got {tuple(out.shape)}"
        )
    if lens_out is not None and lens_out.shape != (q.shape[0],):
        raise ValueError(
            f"lens_out must have shape {(q.shape[0],)}, got {tuple(lens_out.shape)}"
        )
    traits = {
        "logits_dtype": logits_dtype,
        "index_heads": q.shape[1],
        "head_dim": _index_query_head_dim(q),
        "page_size": None if page_size is None else int(page_size),
        "topk": int(topk),
    }
    if solution == "flashinfer_throwaway" and q.shape[0] and slot_order == "selection":
        # Use the padded key capacity in the selection cache key, so nearby
        # request lengths reuse the model-specific choice.
        traits.update(
            workspace_capacity=1 << max(0, kv_workspace_slots.numel() - 1).bit_length(),
        )
    if (index_k_fp8 is None) != (index_k_scale is None):
        raise ValueError(
            "index_k_fp8 and index_k_scale must be provided together for "
            "workspace-row input"
        )
    has_fp8_rows = index_k_fp8 is not None
    has_bf16_rows = index_k_bf16 is not None
    if has_fp8_rows and has_bf16_rows:
        raise ValueError(
            "index_k_fp8/index_k_scale and index_k_bf16 are the workspace rows "
            "of two index-K formats; pass the plane's one"
        )
    has_workspace_rows = has_fp8_rows or has_bf16_rows
    if has_workspace_rows and index_k_cache is not None:
        raise ValueError(
            "index_k_cache and workspace rows (index_k_fp8/index_k_scale or "
            "index_k_bf16) are two sources of index keys; pass one"
        )
    if index_k_cache is not None:
        traits.update(
            _index_k_plane_traits(
                index_k_cache, _index_query_head_dim(q), index_k_format
            )
        )
    elif has_workspace_rows:
        _check_index_k_rows(
            index_k_fp8,
            index_k_scale,
            index_k_bf16,
            head_dim=_index_query_head_dim(q),
            workspace_rows=kv_workspace_slots.numel(),
        )
        traits.update(_index_k_rows_traits("bf16" if has_bf16_rows else "fp8_scaled"))
    else:
        raise ValueError(
            "dsa_prefill_topk needs its index keys: a plane (index_k_cache) or "
            "rows in workspace-row order (index_k_fp8 + index_k_scale, or "
            "index_k_bf16)"
        )
    initial_tokens = int(initial_tokens)
    local_tokens = int(local_tokens)
    features = set(required_features)
    if initial_tokens or local_tokens:
        features.add("forced_initial_local")
    if batch_invariant:
        features.add("batch_invariant")
    if has_workspace_rows:
        features.add(INDEX_K_WORKSPACE_ROWS_FEATURE)
    if row_starts_cpu is not None:
        features.add(ROW_STARTS_CPU_FEATURE)
    signature = _index_query_signature(q.dtype, weights.dtype)
    # Selection matches the order on leaves declaring it; a silent leaf is
    # handled by _sorted_top_k_leaf below.
    traits["slot_order"] = slot_order
    if kernel_plan is None:
        kernel = select_kernel(
            "attention",
            "dsa_prefill_topk",
            signature,
            traits=traits,
            features=frozenset(features) or None,
            solution=solution,
            override=override,
        )
        if slot_order == "sorted":
            kernel = _sorted_top_k_leaf(
                "dsa_prefill_topk",
                kernel,
                signature,
                traits,
                frozenset(features),
                solution=solution,
                override=override,
            )
        spec = _check_logits_dtype(kernel, logits_dtype)
    else:
        kernel_plan.validate(
            "attention",
            "dsa_prefill_topk",
            signature,
            traits=traits,
            features=frozenset(features),
            solution=solution,
            override=override,
        )
        kernel, spec = kernel_plan.kernel, kernel_plan.spec
    candidate_lens_cpu_kwargs = _candidate_lens_cpu_kwargs(spec, candidate_lens_cpu)
    index_k_rows_kwargs = _index_k_rows_kwargs(
        kernel,
        index_k_fp8=index_k_fp8,
        index_k_scale=index_k_scale,
        index_k_bf16=index_k_bf16,
    )
    slot_order_kwargs = _slot_order_kwargs(spec, slot_order, role="top-k")
    shape_params = {
        "tokens": q.shape[0],
        "workspace_rows": kv_workspace_slots.numel(),
        "index_heads": q.shape[1],
        "head_dim": _index_query_head_dim(q),
        "topk": int(topk),
    }
    ShapeCapture.get().record(
        "attention", "dsa_prefill_topk", kernel.name, q.dtype, shape_params
    )
    if _THROWAWAY_CAPTURE_DIR:
        from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk.diagnostics import (
            record_prefill_dispatch,
        )

        record_prefill_dispatch(
            _THROWAWAY_CAPTURE_DIR,
            kernel.name,
            candidate_lens_cpu,
            len(q),
            kv_workspace_slots.numel(),
        )
    with kernel_scope(
        "attention",
        "dsa_prefill_topk",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        kernel_kwargs = {
            "q": q,
            "weights": weights,
            "kv_workspace_slots": kv_workspace_slots,
            "row_starts": row_starts,
            "row_ends": row_ends,
            "topk": topk,
            "softmax_scale": softmax_scale,
            "index_k_cache": index_k_cache,
            "page_size": page_size,
            "max_logits_bytes": max_logits_bytes,
            "out": out,
            "lens_out": lens_out,
            **candidate_lens_cpu_kwargs,
            **index_k_rows_kwargs,
            **slot_order_kwargs,
            "logits_dtype": logits_dtype,
            **_index_k_format_kwargs(index_k_format),
        }
        if row_starts_cpu is not None:
            kernel_kwargs["row_starts_cpu"] = row_starts_cpu
        if q_scales is not None:
            kernel_kwargs["q_scales"] = q_scales
        if initial_tokens or local_tokens:
            kernel_kwargs["initial_tokens"] = initial_tokens
            kernel_kwargs["local_tokens"] = local_tokens
        if batch_invariant:
            kernel_kwargs["batch_invariant"] = True
        return kernel(**kernel_kwargs)


def dsa_paged_score(
    q: torch.Tensor,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_seq_len: int,
    page_size: int,
    q_len_per_req: int,
    out: torch.Tensor | None = None,
    *,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    """Compute FP32 DSA scores in logical token order over paged BF16 keys.

    Args:
        q: Packed BF16 queries [tokens, index_heads, head_dim].
        index_k_cache: Packed BF16 index-key plane [physical_slots, head_dim].
        weights: FP32 head weights [tokens, index_heads], with score scale folded in.
        block_table: INT32 logical-to-physical page map [requests, max_pages].
        context_lens: INT32 visible token count [tokens] for each query, including
            its own position.
        max_seq_len: Output width in tokens, independent of each row's visibility.
        page_size: Number of tokens per physical page.
        q_len_per_req: Consecutive queries per request, 1 for plain decode.
            Query row r uses block_table[r // q_len_per_req].
        out: Optional contiguous FP32 output [tokens, max_seq_len].
        enable_pdl: Signal dependent launches early. None uses the process
            default. A dependent kernel must wait before reading the scores.

    Returns:
        FP32 scores computed as sum_h(weights[h] * relu(dot(q[h], k))).
        Invisible tokens and invalid pages receive -inf.
    """
    if q.ndim != 3 or index_k_cache.ndim != 2:
        raise ValueError("Expected Q [tokens, heads, dim] and K [physical_slots, dim]")
    kernel = select_kernel(
        "attention",
        "dsa_paged_score",
        attention_format_signature(
            q=q,
            index_k_cache=index_k_cache,
            weights=weights,
            block_table=block_table,
            context_lens=context_lens,
        ),
        traits={
            "index_heads": q.shape[1],
            "head_dim": q.shape[2],
            "page_size": page_size,
        },
    )
    return kernel(
        q,
        index_k_cache,
        weights,
        block_table,
        context_lens,
        max_seq_len=max_seq_len,
        page_size=page_size,
        q_len_per_req=q_len_per_req,
        out=out,
        enable_pdl=resolve_enable_pdl(enable_pdl),
    )


@dataclass(frozen=True, kw_only=True)
class DSADecodeTopKConfig:
    """Decode indexer settings shared across steps of different query widths.

    Query and weight dtypes describe the inputs before optional FP8 folding.
    The plan fixes page size, top-k, cache layout, logit precision, slot order
    and the use of deterministic selection or forced windows. Each layer
    checks its actual inputs against that plan.
    """

    page_size: int
    index_heads: int
    head_dim: int
    topk: int
    q_dtype: torch.dtype
    weights_dtype: torch.dtype
    logits_dtype: torch.dtype
    slot_order: str
    batch_invariant: bool
    forced_initial_local: bool
    topk_layout: str
    index_k_format: str
    index_k_layout: str
    # Registry features the scorer must declare besides those of the settings.
    required_features: frozenset[str] = frozenset()

    def traits_and_features(self, q_len: int) -> tuple[dict, frozenset[str]]:
        traits = dict(
            page_size=self.page_size,
            index_heads=self.index_heads,
            head_dim=self.head_dim,
            topk=self.topk,
            q_len=q_len,
            logits_dtype=self.logits_dtype,
            slot_order=self.slot_order,
            index_k_format=self.index_k_format,
            index_k_layout=self.index_k_layout,
        )
        if self.batch_invariant or self.slot_order == "sorted":
            traits["deterministic_logits_dtype"] = self.logits_dtype
        features = set(self.required_features)
        if self.topk_layout == "logical_offsets":
            features.add("logical_offsets")
        elif self.topk_layout != "global_slots":
            raise ValueError(
                f"Unsupported DSA decode top-k layout {self.topk_layout!r}"
            )
        if self.forced_initial_local:
            features.add("forced_initial_local")
        if self.batch_invariant:
            features.add("batch_invariant")
        return traits, frozenset(features)


@dataclass
class DSADecodePlan:
    """The selected scorer, decode configuration and optional GPU schedule."""

    kernel: SelectedKernel
    spec: KernelSpec
    shape: tuple[int, int]
    schedule: torch.Tensor | None
    config: DSADecodeTopKConfig
    accepts_folded_fp8: bool
    pinned_signature: FormatSignature | None

    @property
    def solution(self) -> str:
        return self.spec.solution

    def _validate_inputs(
        self,
        q: torch.Tensor,
        signature: FormatSignature,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        index_k_cache: torch.Tensor,
    ) -> None:
        """Check the layer's tensors against the scorer chosen for this forward."""
        requests, width = self.shape
        if (
            seq_lens.numel() != requests
            or q.shape[0] != requests * width
            or block_table.shape[0] < requests
        ):
            raise ValueError("DSA decode batch shape does not match its plan")
        config = self.config
        if (
            q.shape[1] != config.index_heads
            or _index_query_head_dim(q) != config.head_dim
        ):
            raise ValueError("DSA query heads do not match the decode plan")
        plane = _index_k_plane_traits(
            index_k_cache, config.head_dim, config.index_k_format
        )
        if (
            plane["index_k_format"] != config.index_k_format
            or plane["index_k_layout"] != config.index_k_layout
        ):
            raise ValueError(
                "DSA index-K format or layout does not match the decode plan"
            )

        if self.pinned_signature is not None:
            if signature != self.pinned_signature:
                raise ValueError(
                    f"Input contract changed for planned kernel {self.kernel.name}"
                )
        elif not self.spec.supports_format_signature(signature):
            raise NoKernelFoundError(f"{self.spec.name} cannot consume {signature}")


def _select_decode_topk_kernel(
    signature: FormatSignature,
    traits: dict,
    *,
    features: frozenset[str],
    kernel_plan: KernelPlan | None,
    solution: str | None,
    override: str | None,
    platform: PlatformInfo | None = None,
) -> tuple[SelectedKernel, KernelSpec]:
    """Use the initialization-time scorer when pinned, otherwise select for this width."""
    if kernel_plan is not None:
        kernel_plan.validate(
            "attention",
            "dsa_decode_topk",
            signature,
            traits=traits,
            features=features,
            solution=solution,
            override=override,
        )
        return kernel_plan.kernel, kernel_plan.spec

    kernel = select_kernel(
        "attention",
        "dsa_decode_topk",
        signature,
        traits=traits,
        features=features or None,
        solution=solution,
        override=override,
        platform=platform,
    )
    spec = _check_logits_dtype(kernel, traits["logits_dtype"])
    if solution is not None and spec.solution != solution:
        raise NoKernelFoundError(f"{spec.name} conflicts with solution {solution!r}")
    return kernel, spec


def dsa_decode_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    plan: DSADecodePlan,
    softmax_scale: float,
    index_k_cache: torch.Tensor,
    q_scales: torch.Tensor | None = None,
    seq_lens_2d: torch.Tensor | None = None,
    block_table_base_offsets: torch.Tensor | None = None,
    initial_tokens: int = 0,
    local_tokens: int = 0,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the scorer selected by :func:`dsa_plan` on one layer's paged KV cache.

    Args:
        q: BF16 or E4M3 queries [tokens, index_heads, head_dim], or packed
            MXFP4 uint8 queries with half as many bytes per head.
        weights: Per-token, per-head weights in FP32 or BF16. The outer
            dimension may be strided, as in a fused projection.
        seq_lens: Full KV length of each request, int32 [requests]. For a
            verify window of width k, row j sees seq_lens[req] - k + 1 + j keys.
        block_table: Int32 KV pages [requests, max_pages].
        plan: This forward's scorer, configuration and optional GPU schedule.
        softmax_scale: Multiply each weighted sum of rectified dot products by
            this scale. Use 1.0 when the writer folded it into the weights.
        index_k_cache: The layer's index-K plane in the planned format and layout.
        q_scales: Per-head FP32 scales for E4M3 queries, or int32 UE8M0 scale
            words for MXFP4. Folded E4M3 queries carry their scales in weights.
        seq_lens_2d: Per-token scoring lengths [tokens, 1] for scorers that
            need them. Each row of a request carries its full KV length.
        block_table_base_offsets: Base pages for a compact logical-offset table.
        initial_tokens: Number of positions to keep at the start of each request.
        local_tokens: Number of positions to keep at the end of each causal window.
        out: Optional int32 [tokens, topk] slot buffer with unit column stride.
        lens_out: Optional contiguous int32 [tokens] count buffer.

    Returns:
        Selected physical slots or logical offsets according to the plan,
        padded with -1, and the number of valid entries in each row.
    """
    if not isinstance(plan, DSADecodePlan):
        raise TypeError("DSA decode requires the plan returned by dsa_plan")
    signature = _index_query_signature(q.dtype, weights.dtype)
    plan._validate_inputs(q, signature, seq_lens, block_table, index_k_cache)
    config = plan.config
    q_len_per_req = plan.shape[1]
    initial_tokens = int(initial_tokens)
    local_tokens = int(local_tokens)
    if config.forced_initial_local != bool(initial_tokens or local_tokens):
        raise ValueError("forced_initial_local conflicts with the DSA decode plan")
    if (
        q.dtype == torch.float8_e4m3fn
        and q_scales is None
        and not plan.accepts_folded_fp8
    ):
        raise NoKernelFoundError(
            f"{plan.kernel.name} cannot consume folded FP8 queries"
        )
    if out is not None and out.shape != (q.shape[0], config.topk):
        raise ValueError(
            f"out must have shape {(q.shape[0], config.topk)}, got {tuple(out.shape)}"
        )
    if block_table_base_offsets is not None and config.topk_layout != "logical_offsets":
        raise ValueError(
            "block_table_base_offsets requires topk_layout='logical_offsets'"
        )
    kernel_seq_lens = seq_lens
    if block_table_base_offsets is not None:
        num_reqs = q.shape[0] // q_len_per_req
        if (
            block_table_base_offsets.ndim != 1
            or block_table_base_offsets.numel() < num_reqs
            or block_table_base_offsets.device != seq_lens.device
        ):
            raise ValueError(
                "block_table_base_offsets must have one entry per request on "
                "the same device as seq_lens"
            )
        kernel_seq_lens = (
            (
                seq_lens.to(torch.int64)
                - block_table_base_offsets[:num_reqs].to(torch.int64) * config.page_size
            )
            .clamp(0, int(block_table.shape[1]) * config.page_size)
            .to(torch.int32)
        )
    if lens_out is not None and lens_out.shape != (q.shape[0],):
        raise ValueError(
            f"lens_out must have shape {(q.shape[0],)}, got {tuple(lens_out.shape)}"
        )
    kernel = plan.kernel
    slot_order_kwargs = _slot_order_kwargs(plan.spec, config.slot_order, role="top-k")
    shape_params = {
        "tokens": q.shape[0],
        "max_pages": block_table.shape[1],
        "index_heads": config.index_heads,
        "head_dim": config.head_dim,
        "page_size": config.page_size,
        "topk": config.topk,
        "q_len_per_req": q_len_per_req,
    }
    ShapeCapture.get().record(
        "attention", "dsa_decode_topk", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention",
        "dsa_decode_topk",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        kernel_kwargs = {
            "q": q,
            "weights": weights,
            "seq_lens": kernel_seq_lens,
            "block_table": block_table,
            "page_size": config.page_size,
            "topk": config.topk,
            "softmax_scale": softmax_scale,
            "q_len_per_req": q_len_per_req,
            "index_k_cache": index_k_cache,
            "seq_lens_2d": seq_lens_2d,
            "plan": plan.schedule,
            "out": out,
            "lens_out": lens_out,
            **slot_order_kwargs,
            "logits_dtype": config.logits_dtype,
            **_index_k_format_kwargs(config.index_k_format),
        }
        if config.topk_layout == "logical_offsets":
            kernel_kwargs["topk_layout"] = config.topk_layout
            kernel_kwargs["block_table_base_offsets"] = block_table_base_offsets
        if q_scales is not None:
            kernel_kwargs["q_scales"] = q_scales
        if plan.schedule is not None or config.forced_initial_local:
            kernel_kwargs["initial_tokens"] = initial_tokens
            kernel_kwargs["local_tokens"] = local_tokens
        if plan.schedule is not None or config.batch_invariant:
            kernel_kwargs["batch_invariant"] = config.batch_invariant
        return kernel(**kernel_kwargs)


def _decode_schedule(
    spec: KernelSpec,
    seq_lens_2d: torch.Tensor,
    *,
    config: DSADecodeTopKConfig,
    traits: dict,
    out: torch.Tensor | None,
    platform: PlatformInfo | None,
) -> torch.Tensor | None:
    """Build the selected scorer's GPU schedule only when it needs one."""
    forced = resolve_kernel_override("attention", "dsa_plan", None)
    if "requires_dsa_schedule" not in spec.features:
        if forced:
            raise ValueError(f"{spec.name} does not use a DSA schedule")
        return None

    kernel = select_kernel(
        "attention",
        "dsa_plan",
        format_signature(),
        traits=traits,
        solution=spec.solution,
        platform=platform,
    )
    if forced:
        planner = KernelRegistry.get().get_by_name(kernel.name)
        if planner.solution != spec.solution:
            raise ValueError(
                f"{kernel.name} cannot build a {spec.solution} DSA schedule"
            )

    page_size = traits["page_size"]
    if seq_lens_2d.dtype != torch.int32:
        seq_lens_2d = seq_lens_2d.to(torch.int32)
    params = dict(
        batch_size=seq_lens_2d.shape[0], tokens=seq_lens_2d.numel(), page_size=page_size
    )
    ShapeCapture.get().record(
        "attention", "dsa_plan", kernel.name, seq_lens_2d.dtype, params
    )
    with kernel_scope(
        "attention", "dsa_plan", seq_lens_2d.dtype, kernel_name=kernel.name, **params
    ):
        schedule = kernel(
            seq_lens_2d=seq_lens_2d,
            config=config,
            out=out,
        )
    if schedule is None or (out is not None and schedule is not out):
        raise RuntimeError(f"{kernel.name} must refresh the DSA schedule in place")
    return schedule


def dsa_plan(
    *,
    config: DSADecodeTopKConfig,
    seq_lens_2d: torch.Tensor,
    kernel_plan: KernelPlan | None = None,
    out: DSADecodePlan | None = None,
    solution: str | None = None,
    override: str | None = None,
    platform: PlatformInfo | None = None,
) -> DSADecodePlan:
    """Bind the scorer for [requests, q_len] and prepare its optional schedule.

    Args:
        config: Static indexer geometry, input formats and numerical policy.
        seq_lens_2d: Context lengths [requests, q_len] for this step.
        kernel_plan: Optional initialization-time scorer from :func:`plan_dsa_topk`.
            Without a pin, choose a scorer for the current query width.
        out: Previous forward plan and schedule buffer to refresh in place.
        solution: Restrict the scorer to a provider.
        override: Explicit scorer override. A pin must agree with it.
        platform: Target platform for registry selection.

    Returns:
        A plan shared by all layers of this forward. Its schedule is None
        when the scorer needs no GPU scheduling metadata.
    """
    if seq_lens_2d.ndim != 2 or seq_lens_2d.shape[1] < 1:
        raise ValueError(
            "DSA decode lengths must have shape [requests, q_len] with q_len >= 1"
        )
    shape = tuple(seq_lens_2d.shape)
    traits, features = config.traits_and_features(shape[1])
    score, spec = _select_decode_topk_kernel(
        _index_query_signature(config.q_dtype, config.weights_dtype),
        traits,
        features=features,
        kernel_plan=kernel_plan,
        solution=solution,
        override=override,
        platform=platform,
    )
    _slot_order_kwargs(spec, config.slot_order, role="top-k")
    previous = None
    if out is not None:
        if not isinstance(out, DSADecodePlan):
            raise TypeError("A DSA plan refresh requires the plan returned by dsa_plan")
        if (
            out.config.slot_order != config.slot_order
            or out.config.batch_invariant != config.batch_invariant
        ):
            raise ValueError(
                "Cannot refresh a DSA plan with a different numerical policy"
            )
        # Only a retained GPU buffer ties a refresh to its scheduler.
        previous = out.schedule
        if previous is not None and (
            out.solution != spec.solution
            or "requires_dsa_schedule" not in spec.features
        ):
            raise ValueError(
                "Cannot refresh a DSA schedule with a different scorer backend"
            )
    schedule = _decode_schedule(
        spec,
        seq_lens_2d,
        config=config,
        traits=traits,
        out=previous,
        platform=platform,
    )
    # A fixed numerical plan pins the exact input format, including the
    # writer's choice of whether to fold query scales into the weights.
    pinned_signature = None if kernel_plan is None else kernel_plan.signature
    folded_signature = _index_query_signature(torch.float8_e4m3fn, config.logits_dtype)
    folded = (
        pinned_signature in (None, folded_signature)
        and "folded_query_weights" in spec.features
        and spec.supports_format_signature(folded_signature)
    )
    if out is None:
        return DSADecodePlan(
            kernel=score,
            spec=spec,
            shape=shape,
            schedule=schedule,
            config=config,
            accepts_folded_fp8=folded,
            pinned_signature=pinned_signature,
        )
    out.kernel = score
    out.spec = spec
    out.config = config
    out.schedule = schedule
    out.shape = shape
    out.accepts_folded_fp8 = folded
    out.pinned_signature = pinned_signature
    return out


# Backend registration (side-effect imports)
# isort: off
import tokenspeed_kernel.ops.attention.dsv41  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsa.cuda  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsa.cute_dsl  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsa.trtllm_cutedsl  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsa.deep_gemm  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsa.flashinfer  # noqa: E402,F401
from tokenspeed_kernel.ops.attention.dsa.flashinfer_throwaway import (  # noqa: E402
    PREFILL_THROWAWAY_MAX_KEYS,
    PREFILL_THROWAWAY_MIN_KEYS,
    supports_prefill_throwaway,
    validate_prefill_throwaway_backend,
    warmup_dsa_prefill_topk,
)
import tokenspeed_kernel.ops.attention.dsa.flashinfer_prims  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsa.triton  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsa.gluon  # noqa: E402,F401

if current_platform().is_npu:
    import tokenspeed_kernel.ops.attention.dsa.ascend  # noqa: E402,F401

# isort: on

__all__ = [
    "PREFILL_THROWAWAY_MAX_KEYS",
    "PREFILL_THROWAWAY_MIN_KEYS",
    "current_dsa_prefill_workspaces",
    "dsa_prefill_workspaces",
    "observe_dsa_request_recovery",
    "supports_prefill_throwaway",
    "validate_prefill_throwaway_backend",
    "CANDIDATE_LENS_CPU_FEATURE",
    "INDEX_CANDIDATE_PAGES_FEATURE",
    "INDEX_CANDIDATE_SCORES_OUT_FEATURE",
    "INDEX_K_WORKSPACE_ROWS_FEATURE",
    "MXFP4_INDEX_QUERY_FORMAT",
    "ROW_STARTS_CPU_FEATURE",
    "SLOT_ORDERS",
    "DSADecodePlan",
    "DSADecodeTopKConfig",
    "DSAIndexCandidatePages",
    "DSAIndexCandidatePlan",
    "DSAResources",
    "prepare_dsa_resources",
    "dsa_decode",
    "dsa_decode_dcp_records",
    "dsa_decode_dcp_records_supported",
    "dsa_decode_dcp_records_workspace_bytes",
    "dsa_decode_projected_value",
    "dsa_decode_projected_value_supported",
    "dsa_index_candidates_accepts_pages",
    "dsa_interleave_rope",
    "dsa_paged_score",
    "dsa_prefill",
    "dsa_prefill_dcp_records",
    "dsa_prefill_dcp_records_supported",
    "dsa_prefill_topk",
    "dsa_topk_tie_order_features",
    "warmup_dsa_prefill_topk",
    "dsa_decode_topk",
    "dsa_plan",
    "dsa_quantize_index_query_mxfp4",
    "plan_dsa_index_candidates",
    "plan_dsa_decode_index_candidates",
    "dsa_decode_index_candidates_take_folded_fp8",
    "plan_dsa_topk",
    "select_dsa_prefill_topk_for_rows",
]


def observe_dsa_request_recovery(
    directory, requests, layer, *, rank, size, group, split
):
    """Return a context for recording one layer's per-request recovery counts.

    requests maps packed KV offsets to request IDs. The TP rank, size and
    group determine how to aggregate split rows before writing to directory.
    """
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk.diagnostics import (
        observe_requests,
    )

    return observe_requests(
        directory, requests, layer, rank=rank, size=size, group=group, split=split
    )
