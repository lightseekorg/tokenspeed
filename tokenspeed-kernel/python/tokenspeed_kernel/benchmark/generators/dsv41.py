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

"""Benchmark generators for DeepSeek V4.1 compressed sparse attention.

The generators mirror the V4.1 attention backend: packed page-planar SWA,
global and index caches, a 128-token sliding window, up to 512 compressed rows
selected per query, and the indexer that selects them. Selected rows are spread
evenly over each query's visible history, which matches the selection width and
gather footprint of a real top-k without depending on model weights.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.benchmark.graph import PreparedInvocation
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkRequest,
    BenchmarkStatus,
    PreparedBenchmark,
)
from tokenspeed_kernel.platform import PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, load_builtin_kernels
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "parse_prefill_requests",
    "prefill_batch_layout",
    "prepare_dsv41_cache_gather",
    "prepare_dsv41_index_topk",
    "prepare_dsv41_selected_attention",
    "prepare_dsv41_dense_prefill",
]


_IMPLEMENTED_MODEL_PROFILES = frozenset({"dsv41_flash_tp4"})
_IMPLEMENTED_COMPRESS_RATIOS = frozenset({0, 1, 2})
_IMPLEMENTED_SELECTIONS = frozenset({"full", "full_candidates", "reindex"})
_HEAD_DIM = 512
_INDEX_HEAD_DIM = 128
_PAGE_ROWS = 64
_ROW_BYTES = {"swa": 528, "global": 288, "index": 68}
_ROW_DIMS = {"swa": _HEAD_DIM, "global": _HEAD_DIM, "index": _INDEX_HEAD_DIM}
# Rows quantized per cache_scatter launch while filling a cache.
_FILL_CHUNK_ROWS = 1 << 16
# The backend's decode indexer tile and score tile.
_DECODE_QUERY_TILE = 256
_SCORE_CHUNK_SIZE = 256


@dataclass(frozen=True)
class _DSV41Config:
    model_profile: str
    local_heads: int
    swa_window: int
    index_topk: int
    index_heads: int
    candidate_block_size: int
    candidate_topk_blocks: int

    @property
    def softmax_scale(self) -> float:
        return _HEAD_DIM**-0.5

    @property
    def index_weight_scale(self) -> float:
        return _INDEX_HEAD_DIM**-0.5 * self.index_heads**-0.5


def _invalid(message: str) -> BenchmarkCaseError:
    return BenchmarkCaseError(BenchmarkStatus.INVALID_CASE, message)


def _implemented_value(name: str, value: object, implemented: Collection[object]):
    if value not in implemented:
        accepted = ", ".join(str(item) for item in sorted(implemented))
        raise _invalid(f"Implemented DSV4.1 {name} values: {accepted}")
    return value


def _positive(parameters: dict[str, Any], name: str) -> int:
    value = parameters[name]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise _invalid(f"DSV4.1 {name} must be a positive integer")
    return value


def _nonnegative(parameters: dict[str, Any], name: str) -> int:
    value = parameters[name]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise _invalid(f"DSV4.1 {name} must be a nonnegative integer")
    return value


def _resolve_config(request: BenchmarkRequest) -> _DSV41Config:
    parameters = request.parameters
    if parameters.get("validation") is not None:
        raise _invalid("DSV4.1 benchmark correctness validation is not implemented")
    config = _DSV41Config(
        model_profile=_implemented_value(
            "model_profile", parameters["model_profile"], _IMPLEMENTED_MODEL_PROFILES
        ),
        local_heads=_positive(parameters, "local_heads"),
        swa_window=_positive(parameters, "swa_window"),
        index_topk=_positive(parameters, "index_topk"),
        index_heads=_positive(parameters, "index_heads"),
        candidate_block_size=_positive(parameters, "candidate_block_size"),
        candidate_topk_blocks=_positive(parameters, "candidate_topk_blocks"),
    )
    if config.candidate_block_size != 8:
        raise _invalid("DSV4.1 candidate_block_size must be 8")
    return config


def _common_parameters(config: _DSV41Config) -> dict[str, object]:
    return {
        "model_profile": config.model_profile,
        "local_heads": config.local_heads,
        "head_dim": _HEAD_DIM,
        "swa_window": config.swa_window,
        "index_topk": config.index_topk,
        "index_heads": config.index_heads,
        "index_head_dim": _INDEX_HEAD_DIM,
        "candidate_block_size": config.candidate_block_size,
        "candidate_topk_blocks": config.candidate_topk_blocks,
    }


def _select(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    mode: str,
    signature_roles: dict[str, torch.dtype],
    traits: dict[str, object],
) -> tuple[KernelSpec, Any]:
    load_builtin_kernels()
    signature = format_signature(
        **{role: dense_tensor_format(dtype) for role, dtype in signature_roles.items()}
    )
    try:
        selected = select_kernel(
            "attention",
            mode,
            signature,
            platform=platform,
            traits=traits,
            solution=request.solution,
            override=request.registration,
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error
    spec = KernelRegistry.get().get_by_name(selected.name)
    if spec is None:
        raise BenchmarkCaseError(
            BenchmarkStatus.REGISTRATION_MISSING,
            f"Selected registration {selected.name!r} is not available",
        )
    return spec, selected


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _randn(
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)


def _filled_cache(
    cache_format: str,
    rows: int,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    """Return a packed ``[pages, 64, row_bytes]`` field with ``rows`` valid rows.

    Rows are quantized from random BF16 vectors with the cache codec, so every
    stored byte is a value the attention kernels can meet in serving.
    """
    from tokenspeed_kernel.ops.attention import dsv41

    pages = max(1, math.ceil(rows / _PAGE_ROWS))
    cache = torch.zeros(
        (pages, _PAGE_ROWS, _ROW_BYTES[cache_format]),
        dtype=torch.uint8,
        device="cuda",
    )
    for start in range(0, rows, _FILL_CHUNK_ROWS):
        stop = min(start + _FILL_CHUNK_ROWS, rows)
        values = _randn((stop - start, _ROW_DIMS[cache_format]), generator=generator)
        slots = torch.arange(start, stop, dtype=torch.int64, device="cuda")
        dsv41.cache_scatter(values, cache, slots, cache_format)
    return cache


def spread_rows(
    visible: torch.Tensor, width: int, phase: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ``min(width, visible)`` distinct rows spread over each history.

    Args:
        visible: Integer ``[T]`` visible row counts.
        width: Selection capacity.
        phase: Optional ``[T]`` fractions in [0, 1) that place each history's
            rows that far into their evenly spaced intervals; zero when None.

    Returns:
        Position-sorted int32 ``[T, width]`` logical rows padded with -1, and
        int32 ``[T]`` selected counts.
    """
    visible = visible.to(torch.int64).clamp_min(0)
    lens = visible.clamp_max(width)
    column = torch.arange(width, dtype=torch.int64, device=visible.device)
    offset = 0
    if phase is not None:
        # Clamped so rounding of phase * visible never reaches visible.
        offset = torch.minimum(
            (phase.to(torch.float64) * visible).to(torch.int64),
            (visible - 1).clamp_min(0),
        )[:, None]
    # floor((j * visible + offset) / lens) is strictly increasing in j when
    # visible >= lens, and stays below visible while offset < visible.
    rows = (column[None, :] * visible[:, None] + offset) // lens.clamp_min(1)[:, None]
    rows = rows.masked_fill(column[None, :] >= lens[:, None], -1)
    return rows.to(torch.int32), lens.to(torch.int32)


def _query_positions(
    batch: int, q_len_per_req: int, context_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if context_length < q_len_per_req:
        raise _invalid("DSV4.1 context_length must cover the query tokens")
    offsets = torch.arange(q_len_per_req, dtype=torch.int64, device="cuda")
    positions = (context_length - q_len_per_req + offsets).repeat(batch)
    requests = torch.arange(batch, dtype=torch.int64, device="cuda")
    return positions, requests.repeat_interleave(q_len_per_req)


def prepare_dsv41_selected_attention(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one paged V4.1 decode/verify attention call.

    Each query attends to its 128-token SWA window and, for compressed layers
    (``compress_ratio`` 1 or 2), up to ``index_topk`` global rows. Every
    request keeps its window in a page-aligned ring of the SWA field and its
    compressed history in a separate global field, as the LCM groups do.
    """

    config = _resolve_config(request)
    parameters = request.parameters
    batch = _positive(parameters, "batch")
    q_len_per_req = _positive(parameters, "q_len_per_req")
    context_length = _positive(parameters, "context_length")
    ratio = _implemented_value(
        "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
    )
    spec, kernel = _select(
        request,
        platform,
        "dsv41_selected_attention",
        {"x": torch.bfloat16},
        {"flashmla_eligible": False},
    )

    generator = _generator(request.seed)
    positions, requests = _query_positions(batch, q_len_per_req, context_length)
    tokens = positions.numel()
    q = _randn((tokens, config.local_heads, _HEAD_DIM), generator=generator)
    attn_sink = _randn((config.local_heads,), generator=generator, dtype=torch.float32)

    # The ring holds the window plus the verified tokens without aliasing.
    ring_rows = (
        math.ceil((config.swa_window + q_len_per_req) / _PAGE_ROWS) + 1
    ) * _PAGE_ROWS
    swa_cache = _filled_cache("swa", batch * ring_rows, generator=generator)
    # Valid window slots form a prefix, oldest first.
    swa_lens = (positions + 1).clamp_max(config.swa_window)
    column = torch.arange(config.swa_window, dtype=torch.int64, device="cuda")
    window_positions = (positions - swa_lens + 1)[:, None] + column[None, :]
    swa_slots = (
        (requests[:, None] * ring_rows + window_positions.remainder(ring_rows))
        .masked_fill(column[None, :] >= swa_lens[:, None], -1)
        .to(torch.int32)
    )
    swa_lens = swa_lens.to(torch.int32)

    global_cache = global_slots = global_lens = None
    global_rows = 0
    if ratio:
        global_rows = math.ceil(context_length // ratio / _PAGE_ROWS) * _PAGE_ROWS
        global_cache = _filled_cache(
            "global", batch * max(global_rows, _PAGE_ROWS), generator=generator
        )
        rows, global_lens = spread_rows((positions + 1) // ratio, config.index_topk)
        global_slots = torch.where(
            rows >= 0, rows + (requests * global_rows)[:, None].to(torch.int32), -1
        ).to(torch.int32)

    out = torch.empty_like(q)

    def invoke() -> object:
        return kernel(
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            config.softmax_scale,
            out,
            _DECODE_QUERY_TILE,
            None,
            None,
            None,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "batch": batch,
            "q_len_per_req": q_len_per_req,
            "context_length": context_length,
            "compress_ratio": ratio,
            "swa_ring_rows_per_request": ring_rows,
            "global_rows_per_request": global_rows,
            "selected_width": config.swa_window + (config.index_topk if ratio else 0),
        },
        validation=None,
    )


def prefill_swa_indices(
    positions: torch.Tensor, prefix_begin: int, swa_window: int
) -> torch.Tensor:
    """Workspace rows of each query's SWA window, oldest first, -1 when absent.

    The workspace starts with the retained prefix rows from ``prefix_begin``
    followed by the current chunk, so a position's row is its offset from
    ``prefix_begin``.
    """
    wanted = positions[:, None] - torch.arange(
        swa_window - 1, -1, -1, dtype=positions.dtype, device=positions.device
    )
    return (
        (wanted - prefix_begin).masked_fill(wanted < prefix_begin, -1).to(torch.int32)
    )


_KV_DTYPES = {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}


def parse_prefill_requests(value: object) -> list[tuple[int, int]]:
    """Read a served prefill batch from a case parameter.

    Args:
        value: ``"PREFIX:TOKENS,PREFIX:TOKENS,..."``, one pair a request: the
            tokens cached before its chunk and the chunk's tokens. A string,
            so a suite keeps the whole batch in one case.

    Returns:
        The ``(prefix, tokens)`` pairs, in order.

    Raises:
        BenchmarkCaseError: A pair that is not two integers, a negative
            prefix or an empty chunk.
    """
    if not isinstance(value, str) or not value:
        raise _invalid("DSV4.1 requests must be a 'PREFIX:TOKENS,...' string")
    pairs = []
    for item in value.split(","):
        try:
            prefix, tokens = (int(x) for x in item.split(":"))
        except ValueError:
            raise _invalid(f"DSV4.1 requests: {item!r} is not PREFIX:TOKENS") from None
        if prefix < 0 or tokens <= 0:
            raise _invalid("DSV4.1 requests need PREFIX >= 0 and TOKENS > 0")
        pairs.append((prefix, tokens))
    return pairs


_PREFILL_SELECTIONS = frozenset({"spread", "shared"})
# The golden ratio's fractional part, (sqrt(5) - 1) / 2.
_GOLDEN = 0.6180339887498949


def prefill_batch_layout(
    requests: list[tuple[int, int]],
    swa_window: int,
    index_topk: int,
    ratio: int,
    device: torch.device | str = "cpu",
    selection: str = "spread",
) -> dict[str, Any]:
    """The backend's batched prefill workspace for ``requests``.

    Rows are [every request's compressed history | every request's SWA keys
    (retained prefix, then its chunk)], as ``V41PrefillBatch``; each query
    selects its window (-1 before position 0) then up to ``index_topk``
    history rows spread over its visible history (-1 padded), shifted to its
    request's rows.

    Args:
        requests: ``(prefix, tokens)`` pairs, as ``parse_prefill_requests``
            returns them.
        swa_window: Window rows a query reads.
        index_topk: History rows a query selects at most.
        ratio: The layer's compression ratio, 1 or 2; 0 for a window-only
            layer, which has no history rows.
        device: Device of the returned tensors.
        selection: How much the selections overlap. ``spread`` spreads each
            query's rows over its own visible history, each query at its own
            offset into the evenly spaced intervals, so neighbouring queries
            share almost no rows once the history is several times the width
            (the least reuse); ``shared`` gives every query
            of a request the rows spread over the history visible to its
            chunk's first query (causal for the whole chunk), the full reuse
            of a chunk whose queries select alike.

    Returns:
        ``indices``: int32 ``[tokens, width]`` workspace rows, -1 for none,
        where width is ``swa_window`` plus ``index_topk`` on a compressed
        layer; ``positions``: int64 ``[tokens]``; ``history_rows`` and
        ``swa_rows``: each request's row counts; ``workspace_history_rows``:
        the first window row; ``workspace_rows``: the total.
    """
    if selection not in _PREFILL_SELECTIONS:
        raise ValueError(f"selection must be one of {sorted(_PREFILL_SELECTIONS)}")
    histories = [(p + t) // ratio if ratio else 0 for p, t in requests]
    begins = [max(0, p - (swa_window - 1)) for p, _ in requests]
    swa = [p - b + t for (p, t), b in zip(requests, begins, strict=True)]
    history_rows = sum(histories)
    parts, all_positions = [], []
    history_base, swa_base = 0, history_rows
    for (prefix, tokens), begin, hist, swa_rows in zip(
        requests, begins, histories, swa, strict=True
    ):
        positions = torch.arange(
            prefix, prefix + tokens, dtype=torch.int64, device=device
        )
        window = prefill_swa_indices(positions, begin, swa_window)
        window = torch.where(window >= 0, window + swa_base, -1)
        if ratio:
            visible = (positions + 1) // ratio
            phase = None
            if selection == "shared":
                visible = visible[:1].expand_as(visible)
            else:
                # Golden-ratio steps keep neighbouring queries' offsets apart.
                phase = torch.remainder(positions.to(torch.float64) * _GOLDEN, 1.0)
            selected, _ = spread_rows(visible, index_topk, phase)
            selected = torch.where(selected >= 0, selected + history_base, -1)
            window = torch.cat((window, selected), dim=-1)
        parts.append(window.to(torch.int32))
        all_positions.append(positions)
        history_base += hist
        swa_base += swa_rows
    return {
        "indices": torch.cat(parts).contiguous(),
        "positions": torch.cat(all_positions),
        "history_rows": histories,
        "swa_rows": swa,
        "workspace_history_rows": history_rows,
        "workspace_rows": history_rows + sum(swa),
    }


def _prefill_requests_case(
    request: BenchmarkRequest,
    platform: PlatformInfo,
    config: _DSV41Config,
    ratio: int,
    kv_dtype: str,
) -> PreparedBenchmark:
    """``prepare_dsv41_dense_prefill`` for a served batch of ``requests``."""
    requests = parse_prefill_requests(request.parameters["requests"])
    width = config.swa_window + (config.index_topk if ratio else 0)
    spec, _ = _select(
        request,
        platform,
        "dsv41_dense_prefill",
        {"q": torch.bfloat16, "kv": _KV_DTYPES[kv_dtype]},
        {
            "num_q_heads": config.local_heads,
            "head_dim": _HEAD_DIM,
            "selected_width": width,
            "cache_layout": "dense_workspace",
            "metadata_dtypes": frozenset({torch.int32}),
            "sinks": True,
        },
    )
    selection = _implemented_value(
        "selection", request.parameters.get("selection", "spread"), _PREFILL_SELECTIONS
    )
    layout = prefill_batch_layout(
        requests, config.swa_window, config.index_topk, ratio, "cuda", selection
    )
    generator = _generator(request.seed)
    tokens = layout["indices"].shape[0]
    rows = layout["workspace_rows"]
    first_swa = layout["workspace_history_rows"]
    q = _randn((tokens, config.local_heads, _HEAD_DIM), generator=generator)
    kv = _randn((rows, 1, _HEAD_DIM), generator=generator)
    attn_sink = _randn((config.local_heads,), generator=generator, dtype=torch.float32)
    indices = layout["indices"]
    lens = torch.full((tokens,), width, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    cast = None
    if kv_dtype == "fp8":
        # The backend writes each layer's SWA keys in BF16 and casts them into
        # the E4M3 workspace before the attention: timed with the call.
        swa_bf16 = kv[first_swa:].clone()
        kv = kv.to(torch.float8_e4m3fn)

        def cast() -> None:
            kv[first_swa:].copy_(swa_bf16.clamp(-448.0, 448.0))

    from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

    def invoke() -> object:
        if cast is not None:
            cast()
        return dense_prefill(
            q=q,
            kv=kv,
            indices=indices,
            lens=lens,
            attn_sink=attn_sink,
            softmax_scale=config.softmax_scale,
            out=out,
            lse=None,
            override=spec.name,
            solution=None,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "requests": request.parameters["requests"],
            "tokens": tokens,
            "compress_ratio": ratio,
            "selected_width": width,
            "kv_dtype": kv_dtype,
            "selection": selection,
            "workspace_rows": rows,
        },
        validation=None,
    )


def prepare_dsv41_cache_gather(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare the prefill workspace's history gather of a served batch.

    ``requests`` (as ``prepare_dsv41_dense_prefill``) and ``compress_ratio``
    (1 or 2) give each request's compressed history, ``(prefix + tokens) //
    ratio`` rows; ``cache_gather`` dequantizes them from a packed global cache
    whose 64-row pages are shuffled (``seed``) into the workspace's history
    rows, BF16 or (``out_dtype: fp8``) E4M3 as the FP8 prefill does.

    Args:
        request: The case: ``requests``, ``compress_ratio`` and ``out_dtype``
            (``bf16`` or ``fp8``).
        platform: Platform to select the gather kernel for.

    Returns:
        The selected registration and a call that gathers every history row
        of the batch.
    """
    config = _resolve_config(request)
    parameters = request.parameters
    ratio = _implemented_value("compress_ratio", parameters["compress_ratio"], {1, 2})
    out_dtype = _implemented_value(
        "out_dtype", parameters.get("out_dtype", "bf16"), _KV_DTYPES
    )
    requests = parse_prefill_requests(parameters["requests"])
    spec, _ = _select(request, platform, "dsv41_cache_gather", {"x": torch.uint8}, {})
    rows = sum((p + t) // ratio for p, t in requests)
    generator = _generator(request.seed)
    cache = _filled_cache("global", rows, generator=generator)
    pages = cache.shape[0]
    order = torch.randperm(pages, device="cuda", generator=generator)
    logical = torch.arange(rows, dtype=torch.int64, device="cuda")
    slots = order[logical // _PAGE_ROWS] * _PAGE_ROWS + logical % _PAGE_ROWS
    out = torch.empty((rows, _HEAD_DIM), dtype=_KV_DTYPES[out_dtype], device="cuda")

    from tokenspeed_kernel.ops.attention import dsv41

    def invoke() -> object:
        return dsv41.cache_gather(cache, slots, "global", out)

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "requests": parameters["requests"],
            "compress_ratio": ratio,
            "out_dtype": out_dtype,
            "history_rows": rows,
        },
        validation=None,
    )


def prepare_dsv41_dense_prefill(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one V4.1 prefill selected-attention call over a dense workspace.

    One request contributes ``tokens`` queries after ``prefix_tokens`` cached
    tokens. The BF16 workspace holds the retained SWA prefix, the current
    chunk and, for compressed layers, the whole compressed history; indices
    concatenate the 128-row window with up to ``index_topk`` selected history
    rows, as the backend builds them.

    ``requests`` (``"PREFIX:TOKENS,..."``) instead times a served batch of
    several requests in the backend's workspace order
    (``prefill_batch_layout``). ``kv_dtype: fp8`` (with ``requests``) times the
    E4M3 workspace: the call also casts the SWA keys into it, as the backend
    does each layer.
    """

    config = _resolve_config(request)
    parameters = request.parameters
    kv_dtype = _implemented_value(
        "kv_dtype", parameters.get("kv_dtype", "bf16"), _KV_DTYPES
    )
    if "requests" in parameters:
        ratio = _implemented_value(
            "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
        )
        return _prefill_requests_case(request, platform, config, ratio, kv_dtype)
    if kv_dtype != "bf16":
        raise _invalid("DSV4.1 kv_dtype fp8 needs requests")
    prefix_tokens = _nonnegative(parameters, "prefix_tokens")
    tokens = _positive(parameters, "tokens")
    ratio = _implemented_value(
        "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
    )
    width = config.swa_window + (config.index_topk if ratio else 0)
    spec, _ = _select(
        request,
        platform,
        "dsv41_dense_prefill",
        {"q": torch.bfloat16, "kv": torch.bfloat16},
        {
            "num_q_heads": config.local_heads,
            "head_dim": _HEAD_DIM,
            "selected_width": width,
            "cache_layout": "dense_workspace",
            "metadata_dtypes": frozenset({torch.int32}),
            "sinks": True,
        },
    )

    generator = _generator(request.seed)
    prefix_begin = max(0, prefix_tokens - (config.swa_window - 1))
    swa_rows = prefix_tokens - prefix_begin + tokens
    last_position = prefix_tokens + tokens - 1
    history_rows = (last_position + 1) // ratio if ratio else 0
    q = _randn((tokens, config.local_heads, _HEAD_DIM), generator=generator)
    kv = _randn((swa_rows + history_rows, 1, _HEAD_DIM), generator=generator)
    attn_sink = _randn((config.local_heads,), generator=generator, dtype=torch.float32)
    positions = torch.arange(
        prefix_tokens, prefix_tokens + tokens, dtype=torch.int64, device="cuda"
    )
    indices = prefill_swa_indices(positions, prefix_begin, config.swa_window)
    if ratio:
        selected, _ = spread_rows((positions + 1) // ratio, config.index_topk)
        indices = torch.cat(
            (indices, torch.where(selected >= 0, selected + swa_rows, -1)), dim=-1
        )
    indices = indices.to(torch.int32).contiguous()
    lens = torch.full((tokens,), width, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)

    from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

    def invoke() -> object:
        return dense_prefill(
            q=q,
            kv=kv,
            indices=indices,
            lens=lens,
            attn_sink=attn_sink,
            softmax_scale=config.softmax_scale,
            out=out,
            lse=None,
            override=spec.name,
            solution=None,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "prefix_tokens": prefix_tokens,
            "tokens": tokens,
            "compress_ratio": ratio,
            "selected_width": width,
            "workspace_rows": swa_rows + history_rows,
        },
        validation=None,
    )


def prepare_dsv41_index_topk(
    request: BenchmarkRequest,
    platform: PlatformInfo,
) -> PreparedBenchmark:
    """Prepare one V4.1 indexer call: score index rows and select the top rows.

    ``selection`` picks the indexer layer kind: ``full`` scans the visible
    history, ``full_candidates`` also emits source candidate blocks (the
    candidate-source layer), and ``reindex`` scores only the source's
    ``candidate_topk_blocks`` 8-row blocks. Every query reads its request's
    page table of ``table_pages`` columns; decode tables are sized by the
    serving context capacity rather than by the live history, and the scored
    width follows the table.
    """

    config = _resolve_config(request)
    parameters = request.parameters
    batch = _positive(parameters, "batch")
    q_len_per_req = _positive(parameters, "q_len_per_req")
    context_length = _positive(parameters, "context_length")
    ratio = _implemented_value(
        "compress_ratio", parameters["compress_ratio"], _IMPLEMENTED_COMPRESS_RATIOS
    )
    if ratio == 0:
        raise _invalid("DSV4.1 indexer layers compress their history")
    selection = _implemented_value(
        "selection", parameters["selection"], _IMPLEMENTED_SELECTIONS
    )
    table_pages = _positive(parameters, "table_pages")
    query_chunk_size = _positive(parameters, "query_chunk_size")
    history_pages = math.ceil(context_length // ratio / _PAGE_ROWS)
    if table_pages < history_pages:
        raise _invalid("DSV4.1 table_pages must cover the compressed history")
    spec, kernel = _select(
        request,
        platform,
        "dsv41_index_topk",
        {"x": torch.bfloat16},
        {
            "index_heads": config.index_heads,
            "index_k_format": "mxfp4",
            "index_shards": 1,
            "native_indexer": False,
        },
    )

    generator = _generator(request.seed)
    positions, requests = _query_positions(batch, q_len_per_req, context_length)
    tokens = positions.numel()
    index_q = _randn((tokens, config.index_heads, _INDEX_HEAD_DIM), generator=generator)
    weights = _randn((tokens, config.index_heads), generator=generator).mul_(
        config.index_weight_scale
    )
    # Page zero is the null page; each request owns history_pages live pages.
    index_cache = _filled_cache(
        "index", (1 + batch * history_pages) * _PAGE_ROWS, generator=generator
    )
    column = torch.arange(table_pages, dtype=torch.int32, device="cuda")
    request_tables = torch.where(
        column[None, :] < history_pages,
        1
        + torch.arange(batch, dtype=torch.int32, device="cuda")[:, None] * history_pages
        + column[None, :],
        -1,
    )
    if parameters.get("shared_table", False):
        # Canonical prefill windows score one request: the runtime broadcasts
        # that request's page table row over the window's queries.
        if batch != 1:
            raise _invalid("DSV4.1 shared_table requires a single request")
        page_table = request_tables[:1].expand(tokens, -1)
    else:
        page_table = request_tables[requests].contiguous()
    visible = ((positions + 1) // ratio).to(torch.int32)

    candidate_blocks = None
    candidate_topk = 0
    if selection == "reindex":
        candidate_blocks, _ = spread_rows(
            (visible + config.candidate_block_size - 1) // config.candidate_block_size,
            config.candidate_topk_blocks,
        )
    elif selection == "full_candidates":
        candidate_topk = min(
            config.candidate_topk_blocks,
            table_pages * _PAGE_ROWS // config.candidate_block_size,
        )
    out = (
        torch.empty((tokens, config.index_topk), dtype=torch.int32, device="cuda"),
        torch.empty((tokens,), dtype=torch.int32, device="cuda"),
        torch.empty((tokens, candidate_topk), dtype=torch.int32, device="cuda"),
        torch.empty((tokens,), dtype=torch.int32, device="cuda"),
    )

    # Kernels that resolve slots themselves take a trailing slots argument.
    slots = (None,) if True in spec.traits.get("supports_selection_slots", ()) else ()

    def invoke() -> object:
        from tokenspeed_kernel.ops.attention.dsv41 import new_index_metadata

        # Shared tables are one prefill request (dense); others score paged.
        metadata = (
            new_index_metadata(page_table, visible, None, history_rows=(tokens,))
            if parameters.get("shared_table", False)
            else None
        )
        return kernel(
            index_q,
            weights,
            index_cache,
            page_table,
            visible,
            candidate_blocks,
            config.index_topk,
            candidate_topk,
            config.candidate_block_size,
            query_chunk_size,
            _SCORE_CHUNK_SIZE,
            None,
            out,
            metadata,
            *slots,
        )

    return PreparedBenchmark(
        registration=spec,
        invocation=PreparedInvocation(invoke=invoke),
        parameters={
            **_common_parameters(config),
            "batch": batch,
            "q_len_per_req": q_len_per_req,
            "context_length": context_length,
            "compress_ratio": ratio,
            "selection": selection,
            "table_pages": table_pages,
            "history_pages": history_pages,
            "query_chunk_size": query_chunk_size,
            "score_chunk_size": _SCORE_CHUNK_SIZE,
            "candidate_topk": candidate_topk,
        },
        validation=None,
    )
