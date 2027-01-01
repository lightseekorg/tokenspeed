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

"""Selective MQA scoring on the packed Kimi index-K plane."""

import os
from functools import cache
from typing import NamedTuple

import torch
from tokenspeed_kernel.ops.attention.dsa import (
    CANDIDATE_LENS_CPU_FEATURE,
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
    mxfp4_scoring_weights,
    quantize_index_query_weights,
    store_throwaway_positions,
)
from tokenspeed_kernel.ops.attention.dsa.deep_gemm import _check_out
from tokenspeed_kernel.ops.tuning import get_autotune_max_num_tokens, is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    PlatformInfo,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
    MAX_KEY_ROWS,
    MAX_QUERY_TILE,
    MIN_KEY_ROWS,
    PACKED_TWO_WAVE_KEYS,
    TWO_WAVE_KEYS,
    prepare_kimi_prefill,
    query_tile_limit,
    serving_candidate_factor,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
    validate_prefill_throwaway_backend as validate_prefill_throwaway_backend,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
    warmup_kimi_prefill,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._launch import PrefillPlan

PREFILL_THROWAWAY_MIN_KEYS = MIN_KEY_ROWS
PREFILL_THROWAWAY_MAX_KEYS = MAX_KEY_ROWS

_CAPTURE_DIR = os.environ.get("TOKENSPEED_THROWAWAY_TOPK_CAPTURE_DIR")


class _PrefillGeometry(NamedTuple):
    tile: int
    capacity: int
    topk: int
    logits_dtype: torch.dtype
    heads: int
    width: int
    max_row_keys: int | None


class _PrefillStorage:
    """Share gathered keys and candidate scratch across sequential groups."""

    def __init__(self, capacity, width, device):
        mxfp4 = width == 64
        dtype = torch.uint8 if mxfp4 else torch.float8_e4m3fn
        self.k = torch.empty((capacity, width), dtype=dtype, device=device)
        self.k_scales = (
            torch.empty((capacity, 4), dtype=torch.uint8, device=device)
            if mxfp4
            else torch.empty(capacity, dtype=torch.float32, device=device)
        )
        self.padding = None
        self.mapped_output = None
        self.plans: dict[_PrefillGeometry, PrefillPlan] = {}
        self.mappings = {}
        self.private = None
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
        if self.private is None or self.private.numel() < words:
            # A larger private arena invalidates the views bound by earlier plans.
            if self.private is not None:
                self.plans.clear()
            self.private = torch.empty(words, dtype=torch.int64, device=device)
        return self.private[:words]

    def reacquire(self) -> None:
        if self.pool is not None:
            self.pool.reacquire_frozen(self.pointer)


def _tile_scan_cost(runs, tile):
    """Estimate filter work from the longest causal run in each query tile."""
    offset = peak = cost = 0
    for begin, end, length in runs:
        peak = max(peak, length)
        offset += (end - begin + 7) // 8 * 8
        if offset >= tile:
            cost += peak + (offset // tile - 1) * length
            offset %= tile
            peak = length if offset else 0
    return cost + peak


def _aligned_query_rows(lengths, device, *, tile, reverse_groups):
    """Keep each eight-row MMA group inside one causal run where possible."""
    # Lengths normally increase by one. A missed boundary only affects work
    # balance, since K2 still checks every row's actual start and end.
    cuts = (lengths[1:] != lengths[:-1] + 1).nonzero().flatten() + 1
    if not len(cuts) or len(cuts) * 8 > len(lengths):
        return None
    ends = [*cuts.tolist(), len(lengths)]
    aligned = all(end % 8 == 0 for end in ends[:-1])
    if aligned and len(lengths) <= tile:
        return None
    runs = [
        (begin, end, int(lengths[end - 1]))
        for begin, end in zip([0, *ends[:-1]], ends, strict=True)
    ]
    padded = sum((end - begin + 7) // 8 * 8 for begin, end, _ in runs)
    if padded * 8 > len(lengths) * 9:
        return None
    ordered = sorted(runs, key=lambda run: run[2], reverse=True)
    if aligned and (
        runs == ordered or _tile_scan_cost(ordered, tile) >= _tile_scan_cost(runs, tile)
    ):
        return None
    rows = torch.empty(padded, dtype=torch.int32, device="cpu", pin_memory=True)
    base = 0
    for begin, end, _ in ordered:
        start = base
        stop = base + end - begin
        torch.arange(begin, end, out=rows[base:stop])
        base = (stop + 7) // 8 * 8
        rows[stop:base] = -end
        # Schedule long scans first without changing causal order within an MMA group.
        if reverse_groups:
            groups = rows[start:base].view(-1, 8)
            groups.copy_(groups.flip(0))
    return rows.to(device, non_blocking=True)


class _PrefillWorkspace:
    """Bind one group's geometry to the shared storage for this forward."""

    def __init__(self, shape: _PrefillGeometry, storage: _PrefillStorage):
        self.shape = shape
        self.mxfp4 = shape.width == 64
        self.k = storage.k[: shape.capacity]
        self.k_scales = storage.k_scales[: shape.capacity]
        self.storage = storage

    @property
    def plan(self):
        return self.storage.plans.get(self.shape)

    def _tile_storage(self, q, rows):
        tile = self.shape.tile
        heads, width = q.shape[1:]
        padding = self.storage.padding
        if padding is None or len(padding[0]) < tile:

            def alloc(*shape, dtype):
                return torch.empty(shape, dtype=dtype, device=q.device)

            self.storage.padding = (
                alloc(tile, heads, width, dtype=q.dtype),
                alloc(tile, heads, dtype=torch.int32) if self.mxfp4 else None,
                alloc(tile, heads, dtype=self.shape.logits_dtype),
                alloc(tile, dtype=torch.int32),
                alloc(tile, dtype=torch.int32),
            )
        return tuple(t[:rows] if t is not None else None for t in self.storage.padding)

    def _padded_tile(self, q, scales, weights, starts, ends, pdl, row_map):
        # H32 packs eight query rows into a 256-head sampler tile.
        aligned = len(row_map) if row_map is not None else (len(q) + 7) // 8 * 8
        buffers = self._tile_storage(q, aligned)
        if self.mxfp4:
            bind_mxfp4_index_queries(
                q,
                scales,
                weights,
                starts,
                ends,
                outputs=buffers,
                row_map=row_map,
                enable_pdl=pdl,
            )
        else:
            values, _, factors, lo, hi = buffers
            rows = len(q)
            values[:rows].copy_(q)
            factors[:rows].copy_(weights)
            lo[:rows].copy_(starts)
            hi[:rows].copy_(ends)
            values[rows:].zero_()
            factors[rows:].zero_()
            lo[rows:].copy_(ends[-1:])
            hi[rows:].copy_(ends[-1:])
        return buffers

    def _prepare_plan(self, inputs, pdl):
        tile, capacity = self.shape.tile, self.shape.capacity
        dtype = self.shape.logits_dtype
        if len(inputs[-1]) < tile:
            # Only plan construction needs a full-size output for a short first tile.
            inputs = (
                *self._tile_storage(inputs[0], tile),
                inputs[-1].new_empty((tile, self.shape.topk)),
            )
        q, scales, weights, starts, ends, out = inputs
        key_format = "mxfp4" if self.mxfp4 else "fp8_scaled"
        prepared = prepare_kimi_prefill(
            q,
            self.k,
            self.k_scales,
            weights,
            starts,
            ends,
            out,
            logits_dtype=dtype,
            enable_pdl=pdl,
            candidate_max_factor=serving_candidate_factor(
                tile, key_format, dtype, key_capacity=capacity
            ),
            query_scales=scales,
            candidate_workspace=self.storage,
            max_row_keys=self.shape.max_row_keys,
        )
        return PrefillPlan(prepared, inputs)

    def select(
        self,
        q,
        q_scales,
        weights,
        starts,
        ends,
        pages,
        slots,
        page_size,
        out,
        lengths,
        *,
        candidate_lens_cpu=None,
    ):
        tile = self.shape.tile
        pdl = pdl_enabled()
        gather = (
            gather_mxfp4_index_k_workspace_into
            if self.mxfp4
            else gather_fp8_index_k_workspace_into
        )
        gather(pages, slots, page_size=page_size, codes=self.k, scales=self.k_scales)
        binding = object() if _CAPTURE_DIR and not is_warming_up() else None
        mapping = None
        if candidate_lens_cpu is not None and binding is None and tile >= 1024:
            # One forward can contain equally sized groups with different boundaries.
            cached = self.storage.mappings.get(self.shape)
            if cached is not None and cached[0].is_set_to(candidate_lens_cpu):
                mapping = cached[1]
            elif not torch.cuda.is_current_stream_capturing():
                mapping = _aligned_query_rows(
                    candidate_lens_cpu,
                    q.device,
                    tile=tile,
                    reverse_groups=self.mxfp4 and self.shape.capacity > 65536,
                )
                self.storage.mappings[self.shape] = (candidate_lens_cpu, mapping)
        total = len(q) if mapping is None else len(mapping)
        plan = self.plan
        for begin in range(0, total, tile):
            span = slice(begin, min(begin + tile, total))
            rows = span.stop - begin
            indices = None if mapping is None else mapping[span]
            if indices is not None:
                mapped = self.storage.mapped_output
                if mapped is None or len(mapped) < tile:
                    self.storage.mapped_output = out.new_empty((tile, out.shape[1]))
                ids = self.storage.mapped_output[:rows]
                destination, lens = out, lengths
                values, scales, factors, lo, hi = self._padded_tile(
                    q, q_scales, weights, starts, ends, pdl, indices
                )
            else:
                values = q[span]
                scales = q_scales[span] if self.mxfp4 else None
                factors, lo, hi, ids = (
                    weights[span],
                    starts[span],
                    ends[span],
                    out[span],
                )
                destination, lens = ids, lengths[span]
                if rows % 8 or lo.data_ptr() % 16 or hi.data_ptr() % 16:
                    values, scales, factors, lo, hi = self._padded_tile(
                        values, scales, factors, lo, hi, pdl, None
                    )
            inputs = values, scales, factors, lo, hi, ids
            if plan is None:
                plan = self._prepare_plan(inputs, pdl)
                self.storage.plans[self.shape] = plan
            else:
                self.storage.reacquire()
            if binding is None:
                plan.run_tile(inputs, live_rows=rows, first_tile=begin == 0)
            else:
                from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk.diagnostics import (
                    run_with_diagnostics,
                )

                run_with_diagnostics(
                    plan,
                    values,
                    self.k,
                    self.k_scales,
                    factors,
                    lo,
                    hi,
                    query_scales=scales,
                    live_rows=rows,
                    live_keys=len(slots),
                    directory=_CAPTURE_DIR,
                    binding=binding,
                    inputs=inputs,
                )
            store_throwaway_positions(
                ids, lo, hi, destination, lens, enable_pdl=pdl, row_map=indices
            )


def _forward_workspace(q, capacity, topk, logits_dtype, *, candidate_lens_cpu=None):
    owners = current_dsa_prefill_workspaces()
    if owners is None or torch.cuda.is_current_stream_capturing():
        owners = {}
    stream = (q.device, torch.cuda.current_stream(q.device).cuda_stream)
    max_row_keys = None
    if (
        capacity > TWO_WAVE_KEYS
        and q.dtype == torch.uint8
        and candidate_lens_cpu is not None
        and len(q) >= 1024
    ):
        longest = int(candidate_lens_cpu.max())
        if longest <= TWO_WAVE_KEYS:
            max_row_keys = TWO_WAVE_KEYS
        elif capacity > PACKED_TWO_WAVE_KEYS and longest <= PACKED_TWO_WAVE_KEYS:
            max_row_keys = PACKED_TWO_WAVE_KEYS
    limit = query_tile_limit(
        TWO_WAVE_KEYS if max_row_keys is not None else capacity,
        logits_dtype,
        "mxfp4" if q.dtype == torch.uint8 else "fp8_scaled",
        num_sms=torch.cuda.get_device_properties(q.device).multi_processor_count,
    )
    tile = min(limit, max(8, 1 << (len(q) - 1).bit_length()))
    shape = _PrefillGeometry(
        tile, capacity, topk, logits_dtype, q.shape[1], q.shape[2], max_row_keys
    )
    owner = owners.get(stream)
    if owner is not None and owner.shape == shape:
        return owner
    if (
        owner is None
        or owner.shape.width != shape.width
        or owner.shape.logits_dtype != logits_dtype
        or len(owner.storage.k) < capacity
    ):
        # Plans bind the key addresses. Release the old views before growing.
        owners.pop(stream, None)
        del owner
        storage = _PrefillStorage(capacity, shape.width, q.device)
    else:
        storage = owner.storage
    owner = _PrefillWorkspace(shape, storage)
    owners[stream] = owner
    return owner


def _accepts(*, workspace_capacity, page_size):
    return (
        page_size is not None
        and page_size > 0
        and MIN_KEY_ROWS <= workspace_capacity <= MAX_KEY_ROWS
    )


_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"nvidia"}),
    min_arch_version=ArchVersion(10, 0),
    max_arch_version=ArchVersion(10, 3),
)


def supports_prefill_throwaway(platform: PlatformInfo) -> bool:
    """Return whether this platform can run the Kimi selective prefill kernels."""
    return _CAPABILITY.satisfied_by(platform) and platform.arch_version in (
        ArchVersion(10, 0),
        ArchVersion(10, 3),
    )


@cache
def _warmup_query_binding(device, enable_pdl):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._scales import (
        prepare_filter_inputs,
    )

    q = torch.zeros((8, 32, 64), dtype=torch.uint8, device=device)
    scales = torch.zeros((8, 32), dtype=torch.int32, device=device)
    weights = torch.zeros((8, 32), dtype=torch.bfloat16, device=device)
    bounds = torch.zeros(8, dtype=torch.int32, device=device)
    prepare_filter_inputs(
        torch.empty_like(scales).view(-1),
        scales.view(-1),
        torch.empty_like(bounds, dtype=torch.float32),
        bounds,
        bounds,
        2048,
    )
    mapping = torch.arange(8, device=device, dtype=torch.int32)
    for indices in (None, mapping):
        bind_mxfp4_index_queries(
            q,
            scales,
            weights,
            bounds,
            bounds,
            outputs=(
                torch.empty_like(q),
                torch.empty_like(scales),
                torch.empty_like(weights),
                torch.empty_like(bounds),
                torch.empty_like(bounds),
            ),
            enable_pdl=enable_pdl,
            row_map=indices,
        )
    ids = torch.zeros((8, 2048), device=device, dtype=torch.int32)
    store_throwaway_positions(
        ids,
        bounds,
        bounds,
        torch.empty_like(ids),
        torch.empty_like(bounds),
        enable_pdl=enable_pdl,
        row_map=mapping,
    )


@cache
def _warmup_index_gather(device, page_size, index_k_format, enable_pdl):
    # The gather reads the PDL mode internally. Cache each specialization separately.
    mxfp4 = index_k_format == "mxfp4"
    gather = gather_mxfp4_index_k_workspace if mxfp4 else gather_fp8_index_k_workspace
    pages = torch.zeros(
        (1, page_size * (68 if mxfp4 else 132)), dtype=torch.uint8, device=device
    )
    slots = torch.arange(page_size, device=device, dtype=torch.int64)
    codes, scales = gather(pages, slots, page_size=page_size, capacity=page_size)
    if mxfp4:
        gather_mxfp4_index_k_workspace_into(
            pages, slots, page_size=page_size, codes=codes, scales=scales
        )
    ids = torch.full((1, 2048), -1, dtype=torch.int32, device=device)
    bounds = torch.zeros(1, dtype=torch.int32, device=device)
    store_throwaway_positions(
        ids, bounds, bounds, ids, torch.empty_like(bounds), enable_pdl=enable_pdl
    )


def warmup_dsa_prefill_topk(
    device: torch.device,
    logits_dtype: torch.dtype,
    index_k_format: str,
    *,
    page_size: int,
) -> None:
    """Compile prefill plans at startup without retaining device storage."""
    if not is_warming_up():
        return
    if supports_prefill_throwaway(current_platform()):
        _warmup_index_gather(device, page_size, index_k_format, pdl_enabled())
        max_tile = min(
            MAX_QUERY_TILE,
            max(8, 1 << (get_autotune_max_num_tokens() - 1).bit_length()),
        )
        if index_k_format == "mxfp4" and logits_dtype == torch.bfloat16:
            _warmup_query_binding(device, pdl_enabled())
        warmup_kimi_prefill(
            device, max_tile, MAX_KEY_ROWS, logits_dtype, pdl_enabled(), index_k_format
        )


def _select_prefill(
    q,
    query_scales,
    combined,
    slots,
    starts,
    ends,
    pages,
    page_size,
    topk,
    out,
    lens_out,
    candidate_lens_cpu,
):
    out, lens_out = _check_out(out, lens_out, tokens=len(q), topk=topk, device=q.device)
    if not all(t.is_contiguous() for t in (q, combined, starts, ends, out, lens_out)):
        raise ValueError(
            "Throwaway prefill needs contiguous queries, weights, bounds and outputs"
        )
    if query_scales is not None and not query_scales.is_contiguous():
        raise ValueError("MXFP4 query scales must be contiguous")
    capacity = 1 << (slots.numel() - 1).bit_length()
    workspace = _forward_workspace(
        q, capacity, topk, combined.dtype, candidate_lens_cpu=candidate_lens_cpu
    )
    workspace.select(
        q,
        query_scales,
        combined,
        starts,
        ends,
        pages,
        slots,
        page_size,
        out,
        lens_out,
        candidate_lens_cpu=candidate_lens_cpu,
    )
    return out, lens_out


if supports_prefill_throwaway(current_platform()):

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
                {traits_problem_filter(_accepts, "workspace_capacity", "page_size")}
            ),
        },
        features={CANDIDATE_LENS_CPU_FEATURE},
        priority=Priority.PERFORMANT + 2,
    )
    def flashinfer_throwaway_dsa_prefill_topk_mxfp4(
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
        index_k_format,
        q_scales=None,
        candidate_lens_cpu=None,
    ):
        """Select request-relative positions and lengths from packed E2M1 queries and keys."""
        if (
            index_k_format != "mxfp4"
            or q_scales is None
            or q.dtype != torch.uint8
            or q_scales.dtype != torch.int32
        ):
            raise ValueError(
                "MXFP4 queries require packed E2M1 bytes and UE8M0 scale words"
            )
        combined = mxfp4_scoring_weights(weights, softmax_scale, logits_dtype)
        return _select_prefill(
            q,
            q_scales,
            combined,
            kv_workspace_slots,
            row_starts,
            row_ends,
            index_k_cache.view(-1, page_size * 68),
            page_size,
            topk,
            out,
            lens_out,
            candidate_lens_cpu,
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
            "logits_dtype": frozenset({torch.float32}),
            "topk": frozenset({2048}),
            "problem_filter": frozenset(
                {traits_problem_filter(_accepts, "workspace_capacity", "page_size")}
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
    ):
        """Select request-relative positions and lengths from BF16 or scaled FP8 queries."""
        combined = torch.empty(weights.shape, dtype=logits_dtype, device=q.device)
        if q.dtype == torch.bfloat16:
            if q_scales is not None:
                raise ValueError("External query scales require an FP8 index query")
            q, combined = quantize_index_query_weights(
                q, weights, softmax_scale, weights_out=combined
            )
        else:
            combine_topk_weights(weights, q_scales, softmax_scale, out=combined)
        return _select_prefill(
            q,
            None,
            combined,
            kv_workspace_slots,
            row_starts,
            row_ends,
            index_k_cache.view(-1, page_size * 132),
            page_size,
            topk,
            out,
            lens_out,
            None,
        )
