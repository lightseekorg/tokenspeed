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

"""FlashInfer DSA kernels and deterministic decode indexer top-k.

The trtllm ``indexer_topk_decode`` kernel breaks ties (equal logits competing for
the last selected slot) non-deterministically: repeated runs select *different*
index sets, which makes long-context greedy decode irreproducible and breaks
eager-vs-CUDA-graph parity. flashinfer's radix top-k exposes a stable,
index-ordered tie-break plus a graph-safe path, so the selection is identical
across eager, repeated runs, and CUDA-graph replay -- with zero accuracy loss
(it still selects the mathematically-correct top-k set, only the tie-break and
output order become deterministic).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import torch
from tokenspeed_kernel.ops.attention.dsa._triton.lse import mask_empty_lse_rows
from tokenspeed_kernel.ops.tuning import untuned
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    resolve_enable_pdl,
    with_pdl_default,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import persistent_workspace_region

platform = current_platform()

top_k = None
TopKTieBreak = None

if platform.is_nvidia:
    try:
        from flashinfer import TopKTieBreak, top_k
    except ImportError:
        pass

if platform.is_nvidia and platform.is_hopper_plus:
    from flashinfer.decode import (
        trtllm_batch_decode_with_kv_cache_mla as _trtllm_batch_decode_with_kv_cache_mla,
    )

if platform.is_blackwell or platform.is_hopper:
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

if platform.is_blackwell:
    from flashinfer.batch_invariant.mla import SparseMLAPlan
    from flashinfer.batch_invariant.mla import plan as _batch_invariant_mla_plan


if platform.is_nvidia and platform.is_hopper_plus:
    trtllm_batch_decode_with_kv_cache_mla = with_pdl_default(
        _trtllm_batch_decode_with_kv_cache_mla
    )


_dsa_sparse_workspace_buffers: dict[tuple[torch.device, bool], torch.Tensor] = {}
_dsa_sparse_counter_buffers: dict[torch.device, torch.Tensor] = {}
_retired_dsa_sparse_counter_buffers: list[torch.Tensor] = []
_DSA_SPARSE_WORKSPACE_BYTES = 384 * 1024 * 1024
# LSE stats cost 2 KiB per head and token: LSE calls chunk tokens in a larger workspace.
_DSA_LSE_STATS_SLOT_BYTES = 256 * 8
_DSA_LSE_WORKSPACE_BYTES = 1536 * 1024 * 1024
_DSA_LSE_STATS_BYTES = 1024 * 1024 * 1024
_BATCH_INVARIANT_LATENT = 512


def trtllm_sparse_mla_query_heads(num_heads: int) -> int:
    """The query head count the trtllm-gen sparse MLA core runs ``num_heads``
    heads at: it has no 65..127-head variant, so those run as 128, the
    padding heads zero. A caller that builds the padded query itself saves
    this leaf a copy of every row."""
    return 128 if 64 < num_heads < 128 else num_heads


def _lse_chunk_tokens(kernel_heads: int) -> int:
    """Query tokens per pass of an LSE call at ``kernel_heads`` core heads."""
    return max(1, _DSA_LSE_STATS_BYTES // (kernel_heads * _DSA_LSE_STATS_SLOT_BYTES))


def _register_flashinfer_trtllm_dsa(
    mode: str,
    *,
    name: str,
    q_len_per_req: frozenset[int],
    qk_nope_head_dim: frozenset[int],
    qk_rope_head_dim: frozenset[int],
    topk: frozenset[int],
    features: frozenset[str],
    return_lse: frozenset[bool] = frozenset({False}),
):
    return register_kernel(
        "attention",
        mode,
        name=name,
        solution="flashinfer_trtllm",
        features=set(features),
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(
            "q", "dense", {torch.bfloat16, torch.float8_e4m3fn}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": q_len_per_req,
            "qk_nope_head_dim": qk_nope_head_dim,
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": qk_rope_head_dim,
            "page_size": frozenset({64}),
            "topk": topk,
            "has_kv_cache": frozenset({True}),
            "has_sparse_kv_cache": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": return_lse,
            "topk_layout": frozenset({"global_slots"}),
        },
    )


def _get_dsa_sparse_workspace(
    device: torch.device | str, lse: bool = False
) -> torch.Tensor:
    device = torch.device(device)
    workspace = _dsa_sparse_workspace_buffers.get((device, lse))
    if workspace is None:
        with persistent_workspace_region():
            workspace = torch.zeros(
                _DSA_LSE_WORKSPACE_BYTES if lse else _DSA_SPARSE_WORKSPACE_BYTES,
                dtype=torch.uint8,
                device=device,
            )
        _dsa_sparse_workspace_buffers[(device, lse)] = workspace
    return workspace


def _flashinfer_trtllm_mla_kv_cache(
    kv_cache: torch.Tensor,
    page_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    if kv_cache.dtype != dtype:
        kv_cache = kv_cache.to(dtype)
    if kv_cache.dim() == 2:
        return kv_cache.view(-1, int(page_size), kv_cache.shape[-1]).unsqueeze(1)
    if kv_cache.dim() == 3 and kv_cache.shape[1] == 1:
        return (
            kv_cache.squeeze(1)
            .view(-1, int(page_size), kv_cache.shape[-1])
            .unsqueeze(1)
        )
    if kv_cache.dim() == 4:
        if kv_cache.shape[1] == int(page_size) and kv_cache.shape[2] == 1:
            return kv_cache.permute(0, 2, 1, 3).contiguous()
        if kv_cache.shape[1] == 1 and kv_cache.shape[2] == int(page_size):
            return kv_cache.contiguous()
    raise ValueError(
        "kv_cache must be flat [slots, dim], flat [slots, 1, dim], or paged "
        f"[pages, page_size, 1, dim] for FlashInfer/TRTLLM sparse MLA, got {tuple(kv_cache.shape)}"
    )


def _topk_lens_or_count(
    topk_slots: torch.Tensor, topk_lens: torch.Tensor | None
) -> torch.Tensor:
    if topk_lens is not None:
        return topk_lens.to(device=topk_slots.device, dtype=torch.int32).contiguous()
    return (topk_slots >= 0).sum(dim=-1, dtype=torch.int32).contiguous()


def _get_dsa_sparse_counter_buffer(
    device: torch.device | str,
    num_tokens: int,
    num_heads: int,
) -> torch.Tensor:
    device = torch.device(device)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    required_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        int(num_tokens), int(num_heads), int(sm_count)
    )
    counter = _dsa_sparse_counter_buffers.get(device)
    if counter is None or counter.numel() < required_bytes:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FlashInfer DSA counter workspace must be initialized before "
                "CUDA Graph capture."
            )
        if counter is not None:
            _retired_dsa_sparse_counter_buffers.append(counter)
        # A forward may grow it past its reservation; keep it in the retained region.
        with persistent_workspace_region():
            counter = torch.zeros(required_bytes, dtype=torch.uint8, device=device)
        _dsa_sparse_counter_buffers[device] = counter
    return counter


def reserve_flashinfer_trtllm_dsa_buffers(
    device: torch.device | str, *, num_heads: int, return_lse: bool
) -> None:
    """Allocate the workspace a trtllm-gen sparse MLA call of ``num_heads``
    query heads takes and, for an LSE call, its multi-CTA counter, before any
    forward does.

    Both live in the persistent workspace region the runtime registers, so
    reserving them at startup sizes that region's footprint before the KV
    cache is budgeted and keeps their allocation out of serving. An LSE
    call's counter is sized by its chunk, fixed by the head count; a call
    without an LSE sizes it by its token count, so a longer one still grows it
    in that region. The ``empty_cache`` below matters only to standalone
    calls without a registered region, whose buffers then take segments of
    their own rather than split a freed activation block's.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        # The forward keys these buffers by its tensors' indexed device.
        device = torch.device("cuda", torch.cuda.current_device())
    kernel_heads = trtllm_sparse_mla_query_heads(int(num_heads))
    if (device, return_lse) not in _dsa_sparse_workspace_buffers or (
        return_lse and device not in _dsa_sparse_counter_buffers
    ):
        torch.cuda.empty_cache()
    _get_dsa_sparse_workspace(device, lse=return_lse)
    if return_lse:
        _get_dsa_sparse_counter_buffer(
            device, _lse_chunk_tokens(kernel_heads), kernel_heads
        )


def _prepare_nope_sparse_slots(
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor | None,
    kv_seq_lens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if topk_lens is None or kv_seq_lens is None:
        raise ValueError("NoPE sparse MLA requires topk_lens and kv_seq_lens")
    return (
        torch.nn.functional.pad(topk_slots, (0, 1), value=-1),
        kv_seq_lens.to(device=topk_slots.device, dtype=torch.int32).contiguous(),
        topk_lens.to(device=topk_slots.device, dtype=torch.int32).contiguous(),
    )


def _flashinfer_trtllm_dsa_impl(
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
    enable_pdl: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    del sparse_kv_cache, q_len_per_req
    if kv_cache is None:
        raise RuntimeError("FlashInfer/TRTLLM sparse MLA requires kv_cache")
    if return_lse and qk_rope_head_dim == 0:
        # The NoPE slots include a padding entry the LSE would have to exclude.
        raise RuntimeError(
            "FlashInfer/TRTLLM NoPE sparse MLA does not support return_lse"
        )
    if logit_cap != 0.0:
        raise RuntimeError("FlashInfer/TRTLLM sparse MLA does not support logit_cap")
    if q.dim() == 3:
        num_tokens = q.shape[0]
        q_kernel = q.view(num_tokens, 1, q.shape[1], q.shape[2])
    elif q.dim() == 4:
        num_tokens = q.shape[0] * q.shape[1]
        q_kernel = q.reshape(num_tokens, 1, q.shape[2], q.shape[3])
    else:
        raise ValueError(f"unsupported q shape {tuple(q.shape)}")
    num_heads = q_kernel.shape[2]
    kernel_heads = trtllm_sparse_mla_query_heads(num_heads)
    if kernel_heads != num_heads:
        # Independent heads make zero padding exact; scratch stays call-local.
        padded_q = q_kernel.new_empty((num_tokens, 1, kernel_heads, q_kernel.shape[-1]))
        padded_q[:, :, num_heads:].zero_()
        padded_q[:, :, :num_heads].copy_(q_kernel)
        q_kernel = padded_q
    if topk_slots.dim() != 2 or topk_slots.shape[0] != num_tokens:
        raise ValueError(
            "topk_slots must be [query_tokens, topk], got "
            f"{tuple(topk_slots.shape)} for {num_tokens} query tokens"
        )

    topk_slots = topk_slots.to(device=q.device, dtype=torch.int32).contiguous()
    sparse_topk_lens = None
    if qk_rope_head_dim == 0:
        # KPool's 2051 slots need one padding entry for the TRTLLM kernel.
        topk_slots, seq_lens, sparse_topk_lens = _prepare_nope_sparse_slots(
            topk_slots,
            topk_lens,
            kv_seq_lens,
        )
    else:
        seq_lens = _topk_lens_or_count(topk_slots, topk_lens)

    kv_dtype = q.dtype if q.dtype == torch.float8_e4m3fn else kv_cache.dtype
    kv = _flashinfer_trtllm_mla_kv_cache(kv_cache, page_size, kv_dtype)
    output_shape = (num_tokens, 1, num_heads, int(kv_lora_rank))
    kernel_out = None
    if out is not None:
        if out.dtype != torch.bfloat16 or out.device != q.device:
            raise ValueError("out must have dtype bfloat16 on the query device")
        if out.numel() != math.prod(output_shape):
            raise ValueError(
                f"out has {out.numel()} elements, expected {math.prod(output_shape)}"
            )
        if num_heads == kernel_heads:
            kernel_out = out.view(output_shape)

    # Resolved once: an LSE call runs several chunks, each paying wrapper host time.
    workspace = _get_dsa_sparse_workspace(q.device, lse=return_lse)
    pdl = resolve_enable_pdl(enable_pdl)

    def run(start, stop, counter, kernel_out, lse_out):
        return trtllm_batch_decode_with_kv_cache_mla(
            query=q_kernel[start:stop],
            kv_cache=kv,
            workspace_buffer=workspace,
            qk_nope_head_dim=int(qk_nope_head_dim),
            kv_lora_rank=int(kv_lora_rank),
            qk_rope_head_dim=int(qk_rope_head_dim),
            block_tables=topk_slots[start:stop].view(stop - start, 1, -1),
            seq_lens=seq_lens[start:stop],
            max_seq_len=int(max_seqlen_k),
            sparse_mla_top_k=topk_slots.shape[-1],
            out=kernel_out,
            bmm1_scale=float(k_scale) * float(softmax_scale),
            bmm2_scale=1.0,
            backend="trtllm-gen",
            multi_ctas_kv_counter_buffer=counter,
            sparse_mla_top_k_lens=(
                None if sparse_topk_lens is None else sparse_topk_lens[start:stop]
            ),
            enable_pdl=pdl,
            # The DCP combine merges natural-log LSEs; trtllm-gen defaults to base 2.
            **(
                {"lse": lse_out, "return_lse": True, "return_lse_base": "basee"}
                if return_lse
                else {}
            ),
        )

    lse = None
    if not return_lse:
        counter = _get_dsa_sparse_counter_buffer(q.device, num_tokens, kernel_heads)
        result = run(0, num_tokens, counter, kernel_out, None)
    else:
        chunk = _lse_chunk_tokens(kernel_heads)
        counter = _get_dsa_sparse_counter_buffer(q.device, chunk, kernel_heads)
        result = kernel_out
        if result is None:
            result = torch.empty(
                (num_tokens, 1, kernel_heads, int(kv_lora_rank)),
                dtype=torch.bfloat16,
                device=q.device,
            )
        lse = torch.empty(
            (num_tokens, kernel_heads), dtype=torch.float32, device=q.device
        )
        # Tuning profiles 8192 rows, past the LSE workspace: take the cached tactic.
        with untuned("trtllm_batch_decode_mla"):
            for start in range(0, num_tokens, chunk):
                stop = min(start + chunk, num_tokens)
                run(start, stop, counter, result[start:stop], lse[start:stop])
    result = result.reshape(num_tokens, kernel_heads, int(kv_lora_rank))
    if num_heads != kernel_heads:
        result = result[:, :num_heads]
    if lse is not None:
        # Rows with no local slots get LSE -inf, so DCP combines ignore their output.
        lse = mask_empty_lse_rows(
            lse.reshape(num_tokens, kernel_heads), seq_lens, num_heads
        )
    if out is not None:
        if num_heads != kernel_heads:
            out.copy_(result.reshape_as(out))
        result = out
    elif lse is None:
        result = result.contiguous()
    # DCP combines read strided heads, so padded partials stay a view of padded rows.
    return (result, lse) if lse is not None else result


# Batch-invariant plans per (device, heads, query dtype, RoPE width), with the row counts run.
_batch_invariant_plans: dict[
    tuple[torch.device, int, torch.dtype, int], tuple[SparseMLAPlan, set[int]]
] = {}


def _batch_invariant_plan(
    q: torch.Tensor, num_heads: int, qk_rope_head_dim: int
) -> tuple[SparseMLAPlan, set[int]]:
    key = (q.device, num_heads, q.dtype, qk_rope_head_dim)
    found = _batch_invariant_plans.get(key)
    if found is not None:
        return found
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "warm up the batch-invariant sparse MLA decode before capture"
        )
    with torch.cuda.device(q.device), persistent_workspace_region():
        plan = _batch_invariant_mla_plan(
            q.device,
            num_heads,
            q_dtype=q.dtype,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=1.0,
        )
    return _batch_invariant_plans.setdefault(key, (plan, set()))


def _run_first_row_count(launch: Callable[[], object], device: torch.device) -> None:
    """Run a plan's first call of a row count, whose list, length and LSE
    scratch buffers FlashInfer allocates in that call and keeps (the API takes
    no caller-owned buffers): inside the persistent workspace region, so they
    are released and restored with the runtime's persistent state.

    Raises:
        RuntimeError: If the same call allocates again outside the region,
            i.e. FlashInfer no longer keeps a row count's buffers from its
            first call.
    """
    with torch.cuda.device(device), persistent_workspace_region():
        launch()
    allocated = torch.cuda.memory_stats(device)["allocated_bytes.all.allocated"]
    launch()
    if torch.cuda.memory_stats(device)["allocated_bytes.all.allocated"] != allocated:
        raise RuntimeError(
            "FlashInfer's batch-invariant sparse MLA allocated on a row count it "
            "has run: its plan no longer keeps a count's buffers from the first "
            "call, so they would escape the persistent workspace region"
        )


def _flashinfer_batch_invariant_dsa_impl(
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
    *,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    enable_pdl: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    # Each row reads its own list: lengths and slots stand for the context bounds.
    del sparse_kv_cache, max_seqlen_k, qk_nope_head_dim, q_len_per_req
    del kv_seq_lens, page_size, enable_pdl
    if kv_cache is None:
        raise RuntimeError("FlashInfer batch-invariant sparse MLA requires kv_cache")
    if logit_cap != 0.0:
        raise RuntimeError(
            "FlashInfer batch-invariant sparse MLA does not support logit_cap"
        )
    if kv_lora_rank != _BATCH_INVARIANT_LATENT:
        raise ValueError(f"kv_lora_rank must be 512, got {kv_lora_rank}")
    if kv_cache.dtype != q.dtype:
        raise ValueError(
            f"the query ({q.dtype}) and the cache ({kv_cache.dtype}) must share "
            "a dtype"
        )
    # The run below skips FlashInfer's validation, so a wrong buffer would take raw BF16 bytes.
    if out is not None and (out.dtype != torch.bfloat16 or out.device != q.device):
        raise ValueError("out must have dtype bfloat16 on the query device")
    num_heads = q.shape[-2]
    rows = q.numel() // (num_heads * q.shape[-1])
    plan, seen = _batch_invariant_plan(q, num_heads, qk_rope_head_dim)
    query = q.view(rows, num_heads, q.shape[-1])
    cache = kv_cache.view(-1, kv_cache.shape[-1])
    slots = topk_slots.view(rows, -1)
    lengths = _topk_lens_or_count(slots, topk_lens)
    result = (
        torch.empty(
            (rows, num_heads, _BATCH_INVARIANT_LATENT),
            dtype=torch.bfloat16,
            device=q.device,
        )
        if out is None
        else out.view(rows, num_heads, _BATCH_INVARIANT_LATENT)
    )
    lse = (
        torch.empty((rows, num_heads), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    launch = partial(
        plan.run,
        query,
        cache,
        slots,
        lengths,
        out=result,
        lse=lse,
        return_lse=return_lse,
        softmax_scale=float(k_scale) * float(softmax_scale),
        validate=False,
    )
    if rows in seen:
        launch()
    elif torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"warm up {rows} rows of the batch-invariant sparse MLA decode "
            "before capture"
        )
    else:
        _run_first_row_count(launch, q.device)
        seen.add(rows)
    if lse is None:
        return result if out is None else out
    # Rows with no local slots get LSE -inf, so DCP combines ignore their output.
    lse = lse.masked_fill((lengths == 0)[:, None], -float("inf"))
    return (result if out is None else out), lse


if platform.is_nvidia and platform.is_hopper_plus:

    @_register_flashinfer_trtllm_dsa(
        "dsa_decode",
        name="flashinfer_trtllm_dsa_decode",
        q_len_per_req=frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
        qk_nope_head_dim=frozenset({128, 192}),
        qk_rope_head_dim=frozenset({64}),
        topk=frozenset({512, 1024, 2048}),
        features=frozenset(),
        return_lse=frozenset({False, True}),
    )
    def flashinfer_trtllm_dsa_decode(**kwargs) -> torch.Tensor:
        return _flashinfer_trtllm_dsa_impl(**kwargs)

    @_register_flashinfer_trtllm_dsa(
        "dsa_decode",
        name="flashinfer_trtllm_nope_dsa_decode",
        q_len_per_req=frozenset({1, 2, 3, 4, 5, 6}),
        qk_nope_head_dim=frozenset({256}),
        qk_rope_head_dim=frozenset({0}),
        topk=frozenset({2051}),
        features=frozenset(),
    )
    def flashinfer_trtllm_nope_dsa_decode(**kwargs) -> torch.Tensor:
        return _flashinfer_trtllm_dsa_impl(**kwargs)

    @_register_flashinfer_trtllm_dsa(
        "dsa_prefill",
        name="flashinfer_trtllm_dsa_prefill",
        q_len_per_req=frozenset({1}),
        qk_nope_head_dim=frozenset({128, 192}),
        qk_rope_head_dim=frozenset({64}),
        topk=frozenset({512, 1024, 2048}),
        # One read of a row's selected KV serves all its heads (MQA latent).
        features=frozenset({"row_shard"}),
        return_lse=frozenset({False, True}),
    )
    def flashinfer_trtllm_dsa_prefill(**kwargs) -> torch.Tensor:
        return _flashinfer_trtllm_dsa_impl(**kwargs)

    @_register_flashinfer_trtllm_dsa(
        "dsa_prefill",
        name="flashinfer_trtllm_nope_dsa_prefill",
        q_len_per_req=frozenset({1}),
        qk_nope_head_dim=frozenset({256}),
        qk_rope_head_dim=frozenset({0}),
        topk=frozenset({2051}),
        features=frozenset(),
    )
    def flashinfer_trtllm_nope_dsa_prefill(**kwargs) -> torch.Tensor:
        return _flashinfer_trtllm_dsa_impl(**kwargs)


if platform.is_blackwell:

    # One launch, LSE in-kernel; on SM107 faster than trtllm-gen for KVP decodes over 2048 slots.
    @register_kernel(
        "attention",
        "dsa_decode",
        name="flashinfer_batch_invariant_dsa_decode",
        solution="flashinfer_batch_invariant",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 7),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(
            "q", "dense", {torch.bfloat16, torch.float8_e4m3fn}
        ),
        priority=Priority.SPECIALIZED + 2,
        traits={
            # One cluster per row pays off where a row's heads fill it.
            "num_heads_min": frozenset({96}),
            "q_len": frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
            "qk_nope_head_dim": frozenset({128, 192}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "topk": frozenset({2048}),
            "has_kv_cache": frozenset({True}),
            "has_sparse_kv_cache": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({True}),
            "topk_layout": frozenset({"global_slots"}),
        },
    )
    def flashinfer_batch_invariant_dsa_decode(**kwargs) -> torch.Tensor:
        return _flashinfer_batch_invariant_dsa_impl(**kwargs)


def has_deterministic_decode_topk() -> bool:
    """Whether the flashinfer deterministic top-k fallback is importable."""
    return top_k is not None and TopKTieBreak is not None


def deterministic_decode_topk(
    logits: torch.Tensor,
    out: torch.Tensor,
    topk: int,
) -> None:
    """Select per-row top-``topk`` local offsets deterministically via flashinfer.

    ``logits`` rows must already be pre-masked with ``-inf`` beyond each request's
    valid length; the fallback uses a stable ``tie_break=SMALL`` plus
    ``deterministic`` + ``dsa_graph_safe``. For the length-aware (ragged) path see
    :func:`tokenspeed_kernel.ops.attention.dsa.cuda.ragged_decode_topk`.
    """
    if top_k is None or TopKTieBreak is None:
        raise RuntimeError("flashinfer deterministic top_k is unavailable.")
    _values, indices = top_k(
        logits.contiguous(),
        int(topk),
        deterministic=True,
        tie_break=TopKTieBreak.SMALL,
        dsa_graph_safe=True,
    )
    out.copy_(indices.to(torch.int32))


def row_invariant_topk(
    logits: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor, topk: int
) -> None:
    """Select each row's top-k over its first ``lengths`` columns, row-locally.

    Equal scores resolve toward the lowest column, so the selected set is a
    function of the row alone: batch composition, row count and tiling cannot
    change it (the cluster and ragged top-k kernels switch algorithms and
    CTA splits with the row count). Columns past a row's length come back as
    local offsets >= its length; ``logits`` is masked in place.
    """
    col_ids = torch.arange(logits.shape[1], dtype=torch.int32, device=logits.device)
    logits.masked_fill_(
        col_ids.view(1, -1) >= lengths.to(torch.int32).view(-1, 1), float("-inf")
    )
    if logits.shape[1] < int(topk):
        logits = torch.nn.functional.pad(
            logits, (0, int(topk) - logits.shape[1]), value=float("-inf")
        )
    deterministic_decode_topk(logits, out, int(topk))
