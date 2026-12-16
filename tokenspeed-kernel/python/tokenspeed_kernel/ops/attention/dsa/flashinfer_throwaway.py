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

"""FlashInfer selective MQA scoring on the packed Kimi index-K plane."""

import os
from functools import cache

import torch
from tokenspeed_kernel.ops.attention.dsa import (
    MXFP4_INDEX_QUERY_FORMAT,
    current_dsa_prefill_workspaces,
)
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    bind_mxfp4_index_queries,
    combine_topk_weights,
    gather_fp8_index_k_workspace,
    gather_fp8_index_k_workspace_into,
    gather_mxfp4_index_k_workspace,
    gather_mxfp4_index_k_workspace_into,
    quantize_index_query_weights,
)
from tokenspeed_kernel.ops.attention.dsa._workspace import (
    current_dsa_prefill_query_rows,
)
from tokenspeed_kernel.ops.attention.dsa.deep_gemm import (
    _check_out,
    _mxfp4_scoring_weights,
)
from tokenspeed_kernel.ops.tuning import get_autotune_max_num_tokens, is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
    MAX_KEY_ROWS,
    MAX_QUERY_TILE,
    prepare_kimi_prefill,
    query_tile_limit,
    serving_candidate_factor,
    warmup_kimi_prefill,
)

_CAPTURE_DIR = os.environ.get("TOKENSPEED_THROWAWAY_TOPK_CAPTURE_DIR")


def _pad_row_bounds(
    starts: torch.Tensor, ends: torch.Tensor, pad: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # Padding rows have no keys. Use the last exclusive end for both bounds
    # to keep ends monotone without sending dummy queries to exact recovery.
    empty = ends[-1:].expand(pad)
    return torch.cat((starts, empty)), torch.cat((ends, empty))


class _CandidateWorkspace:
    """Borrow only frozen scratch whose address is stable for the bound plan."""

    def __init__(self):
        self.pool = None
        self.pointer = 0

    def __call__(self, words: int, device: torch.device) -> torch.Tensor:
        owners = current_dsa_prefill_workspaces()
        scratch = owners["scratch"] if owners else None
        if scratch is not None and not torch.cuda.is_current_stream_capturing():
            pool, stream = scratch
            if (
                pool.frozen
                and stream.device == device
                and stream == torch.cuda.current_stream(device)
                and ((words * 8 + 255) // 256 * 256) <= pool.capacity_bytes
            ):
                (arena,) = pool.allocate(((words,), torch.int64))
                # The pool may have been created with an unindexed "cuda".
                if arena.device == device:
                    self.pool = pool
                    self.pointer = arena.data_ptr()
                    return arena
        return torch.empty(words, dtype=torch.int64, device=device)

    def reacquire(self) -> None:
        # _forward_workspace already keys owners by forward, device and
        # current stream, and excludes capture before returning an owner.
        if self.pool is not None:
            self.pool.reacquire_frozen(self.pointer)


class _PrefillWorkspace:
    """Own one prepared tile on one stream for the lifetime of one forward."""

    def __init__(self, tile, capacity, topk, device, dtype, heads, width):
        self.shape = (tile, capacity, topk, dtype, heads, width)
        self.mxfp4 = width == 64
        storage = torch.uint8 if self.mxfp4 else torch.float8_e4m3fn
        self.q = torch.empty((tile, heads, width), dtype=storage, device=device)
        self.q_scales = (
            torch.empty((tile, heads), dtype=torch.int32, device=device)
            if self.mxfp4
            else None
        )
        self.weights = torch.empty((tile, heads), dtype=dtype, device=device)
        self.starts = torch.empty(tile, dtype=torch.int32, device=device)
        self.ends = torch.empty_like(self.starts)
        self.k = torch.empty((capacity, width), dtype=storage, device=device)
        self.k_scales = (
            torch.empty((capacity, 4), dtype=torch.uint8, device=device)
            if self.mxfp4
            else torch.empty(capacity, dtype=torch.float32, device=device)
        )
        self.indices = torch.empty((tile, topk), dtype=torch.int32, device=device)
        self.candidate_workspace = _CandidateWorkspace()
        self.plan = None

    def select(
        self, q, q_scales, weights, starts, ends, pages, slots, page_size, out, lengths
    ):
        pdl = pdl_enabled()
        gather = (
            gather_mxfp4_index_k_workspace_into
            if self.mxfp4
            else gather_fp8_index_k_workspace_into
        )
        gather(pages, slots, page_size=page_size, codes=self.k, scales=self.k_scales)
        tile = len(self.q)
        binding = object() if _CAPTURE_DIR and not is_warming_up() else None
        for begin in range(0, len(q), tile):
            span = slice(begin, min(begin + tile, len(q)))
            rows = span.stop - begin
            if self.mxfp4:
                bind_mxfp4_index_queries(
                    q[span],
                    q_scales[span],
                    weights[span],
                    starts[span],
                    ends[span],
                    lengths[span],
                    outputs=(
                        self.q,
                        self.q_scales,
                        self.weights,
                        self.starts,
                        self.ends,
                    ),
                    topk=self.indices.shape[1],
                    enable_pdl=pdl,
                )
            else:
                self.q[:rows].copy_(q[span])
                self.weights[:rows].copy_(weights[span])
                self.starts[:rows].copy_(starts[span])
                self.ends[:rows].copy_(ends[span])
                if rows < tile:
                    self.q[rows:].zero_()
                    self.weights[rows:].zero_()
                    self.starts[rows:].copy_(ends[span][-1:])
                    self.ends[rows:].copy_(ends[span][-1:])
                torch.clamp(
                    ends[span] - starts[span],
                    min=0,
                    max=self.indices.shape[1],
                    out=lengths[span],
                )
            key_format = "mxfp4" if self.mxfp4 else "fp8_scaled"
            if self.plan is None:
                self.plan = prepare_kimi_prefill(
                    self.q,
                    self.k,
                    self.k_scales,
                    self.weights,
                    self.starts,
                    self.ends,
                    self.indices,
                    logits_dtype=self.weights.dtype,
                    enable_pdl=pdl,
                    candidate_max_factor=serving_candidate_factor(
                        tile, key_format, self.weights.dtype
                    ),
                    query_scales=self.q_scales,
                    candidate_workspace=self.candidate_workspace,
                )
            else:
                self.candidate_workspace.reacquire()
            if binding is None:
                self.plan.run()
            else:
                from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk.diagnostics import (
                    run_with_diagnostics,
                )

                run_with_diagnostics(
                    self.plan,
                    self.q,
                    self.k,
                    self.k_scales,
                    self.weights,
                    self.starts,
                    self.ends,
                    query_scales=self.q_scales,
                    live_rows=rows,
                    live_keys=len(slots),
                    directory=_CAPTURE_DIR,
                    binding=binding,
                )
            out[span].copy_(self.indices[:rows])


def _forward_workspace(q, capacity, topk, logits_dtype):
    owners = current_dsa_prefill_workspaces()
    if owners is None or not len(q) or torch.cuda.is_current_stream_capturing():
        return None
    stream = (q.device, torch.cuda.current_stream(q.device).cuda_stream)
    longest = max(len(q), current_dsa_prefill_query_rows())
    limit = query_tile_limit(
        capacity, logits_dtype, "mxfp4" if q.dtype == torch.uint8 else "fp8_scaled"
    )
    rows = min(limit, longest)
    tile = max(8, 1 << (rows - 1).bit_length())
    shape = (tile, capacity, topk, logits_dtype, q.shape[1], q.shape[2])
    owner = owners.get(stream)
    if owner is None or owner.shape != shape:
        owners.pop(stream, None)
        del owner
        owner = _PrefillWorkspace(
            tile, capacity, topk, q.device, logits_dtype, q.shape[1], q.shape[2]
        )
        owners[stream] = owner
    return owner


def _accepts(*, indexer_model, workspace_capacity):
    # The raw selective operator addresses at most 2**20 continuous keys.
    return (
        indexer_model == "Kimi-K3.1-Pro" and 2048 < workspace_capacity <= MAX_KEY_ROWS
    )


_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"nvidia"}),
    min_arch_version=ArchVersion(10, 0),
    max_arch_version=ArchVersion(10, 3),
)


@cache
def _warmup_query_binding(device, enable_pdl):
    q = torch.zeros((8, 32, 64), dtype=torch.uint8, device=device)
    scales = torch.zeros((8, 32), dtype=torch.int32, device=device)
    weights = torch.zeros((8, 32), dtype=torch.bfloat16, device=device)
    bounds = torch.zeros(8, dtype=torch.int32, device=device)
    bind_mxfp4_index_queries(
        q,
        scales,
        weights,
        bounds,
        bounds,
        torch.empty_like(bounds),
        outputs=(
            torch.empty_like(q),
            torch.empty_like(scales),
            torch.empty_like(weights),
            torch.empty_like(bounds),
            torch.empty_like(bounds),
        ),
        topk=2048,
        enable_pdl=enable_pdl,
    )


def warmup_dsa_prefill_topk(
    indexer_model: str,
    device: torch.device,
    logits_dtype: torch.dtype,
    index_k_format: str,
) -> None:
    """Prepare the opted-in model's long-context kernels during startup.

    The startup queries themselves can have fewer than 65,536 visible keys.
    The compiled shapes use dummy data and retain no device storage.
    """
    if not is_warming_up() or indexer_model != "Kimi-K3.1-Pro":
        return
    if _CAPABILITY.satisfied_by(current_platform()):
        max_tile = min(
            MAX_QUERY_TILE,
            max(8, 1 << (get_autotune_max_num_tokens() - 1).bit_length()),
        )
        if index_k_format == "mxfp4" and logits_dtype == torch.bfloat16:
            _warmup_query_binding(device, pdl_enabled())
        warmup_kimi_prefill(
            device, max_tile, MAX_KEY_ROWS, logits_dtype, pdl_enabled(), index_k_format
        )


if _CAPABILITY.satisfied_by(current_platform()):

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="flashinfer_throwaway_dsa_prefill_topk_mxfp4",
        solution="flashinfer_throwaway",
        capability=_CAPABILITY,
        signatures=frozenset(
            format_signature(q=MXFP4_INDEX_QUERY_FORMAT, weights=dense_tensor_format(w))
            for w in (torch.float32, torch.bfloat16)
        ),
        traits={
            "head_dim": frozenset({128}),
            "index_heads": frozenset({32}),
            "index_k_format": frozenset({"mxfp4"}),
            "index_k_layout": frozenset({"packed"}),
            "logits_dtype": frozenset({torch.bfloat16}),
            "topk": frozenset({2048}),
            "problem_filter": frozenset(
                {traits_problem_filter(_accepts, "indexer_model", "workspace_capacity")}
            ),
        },
        priority=Priority.PERFORMANT + 2,
    )
    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="flashinfer_throwaway_dsa_prefill_topk",
        solution="flashinfer_throwaway",
        capability=_CAPABILITY,
        signatures=frozenset(
            format_signature(q=dense_tensor_format(q), weights=dense_tensor_format(w))
            for q in (torch.bfloat16, torch.float8_e4m3fn)
            for w in (torch.float32, torch.bfloat16)
        ),
        traits={
            "head_dim": frozenset({128}),
            "index_heads": frozenset({32}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed"}),
            "logits_dtype": frozenset({torch.float32, torch.bfloat16}),
            "topk": frozenset({2048}),
            "problem_filter": frozenset(
                {traits_problem_filter(_accepts, "indexer_model", "workspace_capacity")}
            ),
        },
        priority=Priority.PERFORMANT + 2,
    )
    def flashinfer_throwaway_dsa_prefill_topk(
        q,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        *,
        topk,
        logits_dtype,
        softmax_scale,
        index_k_cache,
        page_size,
        max_logits_bytes,
        out,
        lens_out,
        q_scales=None,
        index_k_format=None,
    ):
        out, lens_out = _check_out(
            out, lens_out, tokens=len(q), topk=topk, device=q.device
        )
        capacity = 1 << (kv_workspace_slots.numel() - 1).bit_length()
        if index_k_format == "mxfp4":
            if (
                q_scales is None
                or q.dtype != torch.uint8
                or q_scales.dtype != torch.int32
            ):
                raise ValueError(
                    "MXFP4 queries require packed E2M1 bytes and UE8M0 scale words"
                )
            query_scales = q_scales.contiguous()
            combined = _mxfp4_scoring_weights(
                weights, softmax_scale, logits_dtype, q.device
            )
            workspace = _forward_workspace(q, capacity, topk, logits_dtype)
            if workspace is not None:
                workspace.select(
                    q,
                    query_scales,
                    combined,
                    row_starts,
                    row_ends,
                    index_k_cache.view(-1, page_size * 68),
                    kv_workspace_slots,
                    page_size,
                    out,
                    lens_out,
                )
                return out, lens_out
            keys, scales = gather_mxfp4_index_k_workspace(
                index_k_cache.view(-1, page_size * 68),
                kv_workspace_slots,
                page_size=page_size,
                capacity=capacity,
            )
        else:
            query_scales = None
            combined = torch.empty(weights.shape, dtype=logits_dtype, device=q.device)
            if q.dtype == torch.bfloat16:
                if q_scales is not None:
                    raise ValueError("External query scales require an FP8 index query")
                q, combined = quantize_index_query_weights(
                    q, weights, softmax_scale, weights_out=combined
                )
            else:
                combine_topk_weights(weights, q_scales, softmax_scale, out=combined)
            workspace = _forward_workspace(q, capacity, topk, logits_dtype)
            if workspace is not None:
                workspace.select(
                    q,
                    None,
                    combined,
                    row_starts,
                    row_ends,
                    index_k_cache.view(-1, page_size * 132),
                    kv_workspace_slots,
                    page_size,
                    out,
                    lens_out,
                )
                return out, lens_out
            keys, scales = gather_fp8_index_k_workspace(
                index_k_cache.view(-1, page_size * 132),
                kv_workspace_slots,
                page_size=page_size,
                capacity=capacity,
            )
        torch.clamp(row_ends - row_starts, min=0, max=topk, out=lens_out)
        # A 64K crossing can start partway through a packed bounds vector.
        # The CuTe kernels bind their 1-D input pointers with 16-byte alignment.
        if row_starts.data_ptr() % 16:
            row_starts = row_starts.clone()
        if row_ends.data_ptr() % 16:
            row_ends = row_ends.clone()
        key_format = "mxfp4" if query_scales is not None else "fp8_scaled"
        limit = query_tile_limit(capacity, logits_dtype, key_format)
        begin = 0
        while begin < len(q):
            rows = min(limit, len(q) - begin)
            end = begin + rows
            tile = max(8, 1 << (end - begin - 1).bit_length())
            values, factors = q[begin:end], combined[begin:end]
            words = None if query_scales is None else query_scales[begin:end]
            starts, ends = row_starts[begin:end], row_ends[begin:end]
            indices = out[begin:end]
            pad = tile - len(values)
            if pad:
                values = torch.nn.functional.pad(
                    values.view(torch.uint8), (0, 0, 0, 0, 0, pad)
                ).view(q.dtype)
                factors = torch.nn.functional.pad(factors, (0, 0, 0, pad))
                if words is not None:
                    words = torch.nn.functional.pad(words, (0, 0, 0, pad))
                starts, ends = _pad_row_bounds(starts, ends, pad)
            copy_indices = bool(pad) or not indices.is_contiguous()
            if copy_indices:
                indices = torch.empty((tile, topk), device=q.device, dtype=torch.int32)
            plan = prepare_kimi_prefill(
                values,
                keys,
                scales,
                factors,
                starts,
                ends,
                indices,
                logits_dtype=logits_dtype,
                enable_pdl=pdl_enabled(),
                candidate_max_factor=serving_candidate_factor(
                    tile, key_format, logits_dtype
                ),
                query_scales=words,
            )
            if _CAPTURE_DIR and not is_warming_up():
                from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk.diagnostics import (
                    run_with_diagnostics,
                )

                run_with_diagnostics(
                    plan,
                    values,
                    keys,
                    scales,
                    factors,
                    starts,
                    ends,
                    query_scales=words,
                    live_rows=rows,
                    live_keys=kv_workspace_slots.numel(),
                    directory=_CAPTURE_DIR,
                )
            else:
                plan.run()
            if copy_indices:
                out[begin:end].copy_(indices[: end - begin])
            # Drop the bound arena before constructing the next tile.
            del plan
            begin = end
        return out, lens_out
