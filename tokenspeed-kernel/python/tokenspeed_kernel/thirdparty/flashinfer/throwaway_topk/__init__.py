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

"""CuTeDSL and PrimsTS prefill plans for the Kimi FP8 and MXFP4 indexer."""

import os
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from inspect import signature

import torch
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._tiles import (
    MAX_QUERY_TILE as MAX_QUERY_TILE,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._tiles import (
    query_rows_per_tile,
)

_PRIMSTS = os.environ.get("TOKENSPEED_THROWAWAY_PRIMSTS") == "1"

MAX_KEY_ROWS = 1 << 20
CANDIDATE_MAX_FACTOR = 18


def query_tile_limit(
    key_capacity: int, logits_dtype: torch.dtype, index_k_format: str
) -> int:
    """Return the query tile bound shared by warmup and both launch paths."""
    return query_rows_per_tile(key_capacity, index_k_format, logits_dtype.itemsize)


def serving_candidate_factor(
    tile: int, index_k_format: str, logits_dtype: torch.dtype
) -> int:
    """Choose the candidate capacity for the configured score format."""
    if index_k_format == "mxfp4" and logits_dtype == torch.bfloat16:
        # Leave room for eight header words per row in the 256 MiB pool.
        return 15 if tile == 1024 else 24
    if (
        tile >= 1024
        and index_k_format == "fp8_scaled"
        and logits_dtype == torch.float32
    ):
        return 8
    return CANDIDATE_MAX_FACTOR


@cache
def warmup_kimi_prefill(
    device: torch.device,
    max_tile: int,
    max_keys: int,
    logits_dtype: torch.dtype,
    enable_pdl: bool,
    index_k_format: str,
) -> None:
    """Compile the permitted tile and key-capacity pairs, retaining no tensors.

    The bounds are powers of two, capped at the serving tile and key limits.
    FlashInfer compiles each stage while binding the plan, before run().
    """
    mxfp4 = index_k_format == "mxfp4"
    width = 64 if mxfp4 else 128
    dtype = torch.uint8 if mxfp4 else torch.float8_e4m3fn
    q = torch.empty((max_tile, 32, width), device=device, dtype=dtype)
    keys = torch.empty((max_keys, width), device=device, dtype=dtype)
    if mxfp4:
        query_scales = torch.empty((max_tile, 32), device=device, dtype=torch.int32)
        scales = torch.empty((max_keys, 4), device=device, dtype=torch.uint8)
    else:
        query_scales = None
        scales = torch.empty(max_keys, device=device, dtype=torch.float32)
    weights = torch.empty((max_tile, 32), device=device, dtype=logits_dtype)
    bounds = torch.zeros(max_tile, device=device, dtype=torch.int32)
    out = torch.empty((max_tile, 2048), device=device, dtype=torch.int32)
    for key_exp in range(12, max_keys.bit_length()):
        capacity = 1 << key_exp
        limit = min(max_tile, query_tile_limit(capacity, logits_dtype, index_k_format))
        for tile_exp in range(3, limit.bit_length()):
            tile = 1 << tile_exp
            prepare_kimi_prefill(
                q[:tile],
                keys[:capacity],
                scales[:capacity],
                weights[:tile],
                bounds[:tile],
                bounds[:tile],
                out[:tile],
                logits_dtype=logits_dtype,
                enable_pdl=enable_pdl,
                candidate_max_factor=serving_candidate_factor(
                    tile, index_k_format, logits_dtype
                ),
                query_scales=None if query_scales is None else query_scales[:tile],
            )


@cache
def _mxfp4_bf16_prefill():
    # Isolate the MXFP4 sampler from concurrent FlashInfer plan constructors.
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill import api

    spec = spec_from_file_location(f"{api.__package__}._kimi_mxfp4_bf16", api.__file__)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load FlashInfer's selective prefill implementation")
    private = module_from_spec(spec)
    spec.loader.exec_module(private)
    original_policy = private._row_sampling_policy

    def sampling_policy(*args, **kwargs):
        return dict(
            original_policy(*args, **kwargs), count_override=2048, rank_sigma=5.0
        )

    private._row_sampling_policy = sampling_policy
    return private.ThrowawayTopK


def select_prefill_backend(
    tile_rows: int,
    key_capacity: int,
    *,
    mxfp4: bool,
    logits_dtype: torch.dtype,
    enable_primsts: bool,
) -> str:
    """Return the filter for a padded query tile and its KV capacity."""
    if not enable_primsts or tile_rows != 1024:
        return "cutedsl"
    if mxfp4:
        if logits_dtype == torch.bfloat16 and (
            key_capacity == 131072 or key_capacity > 262144
        ):
            return "primsts"
    elif logits_dtype == torch.float32 and 65536 <= key_capacity <= 262144:
        return "primsts"
    return "cutedsl"


@cache
def _supports_backend(constructor) -> bool:
    # CuTeDSL-only builds have no backend keyword.
    return "backend" in signature(constructor).parameters


def prepare_kimi_prefill(
    q: torch.Tensor,
    keys: torch.Tensor,
    key_scales: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    out: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    enable_pdl: bool,
    candidate_max_factor: int,
    query_scales: torch.Tensor | None = None,
    candidate_workspace=None,
):
    """Bind contiguous indexer tensors and return the prepared four-stage operator.

    MXFP4 Q and K store 64 packed E2M1 bytes per head, with int32 query
    scale words and four UE8M0 bytes per key. For the FP8 format,
    Q is E4M3 [rows, 32, 128], keys are E4M3 [keys, 128], and key_scales
    holds one FP32 multiplier per key. Weights include the per-head Q scales.
    Starts and exclusive ends describe each query's visible workspace rows.
    The operator writes int32 indices into out [rows, 2048] on every run.
    An optional candidate_workspace(words, device) lends frozen stream-local
    scratch. The caller must reacquire it before each reuse of the plan.
    """
    from flashinfer.experimental.attn_scores.kernels.selective_topk.api import (
        ThrowawayTopK,
    )

    mxfp4 = query_scales is not None
    native_mxfp4 = mxfp4 and logits_dtype == torch.bfloat16
    policy = {"candidate_max_factor": candidate_max_factor}
    if native_mxfp4 and len(keys) == 262144 and len(q) in (1024, 2048):
        policy.update(kv_pairing=True, shared_kv_queries=True)
    if native_mxfp4 and q.shape[1] != 32:
        raise ValueError("Kimi MXFP4 prefill requires 32 query heads")
    backend = select_prefill_backend(
        len(q),
        len(keys),
        mxfp4=mxfp4,
        logits_dtype=logits_dtype,
        enable_primsts=_PRIMSTS,
    )
    # The plan owns its input bindings. Only candidate storage is shared.
    if len(q) >= 1024 and candidate_workspace is not None:
        policy["candidate_workspace"] = candidate_workspace
    constructor = _mxfp4_bf16_prefill() if native_mxfp4 else ThrowawayTopK
    model = {} if native_mxfp4 else {"model_config": "Kimi-K3.1-Pro"}
    if _supports_backend(constructor):
        model["backend"] = backend
    elif backend == "primsts":
        raise RuntimeError("PrimsTS requires a backend-aware FlashInfer prefill build")
    plan = constructor(
        q,
        keys,
        weights,
        starts,
        ends,
        k_scale=key_scales,
        q_scale=query_scales,
        out=out,
        top_k=2048,
        **model,
        compression_ratio=1,
        logits_dtype=logits_dtype,
        math_mode="native_bf16" if logits_dtype == torch.bfloat16 else "relu_strict",
        pdl=enable_pdl,
        _filter_config=policy,
    )
    if "backend" in model and plan.resolved_backend != backend:
        raise RuntimeError(f"Requested {backend} prefill, got {plan.resolved_backend}")
    if backend == "primsts" and native_mxfp4:
        if not plan.prims_mxfp4:
            raise RuntimeError("FlashInfer did not bind the PrimsTS MXFP4 filter")
    elif backend == "primsts":
        if not plan._prims_banked_candidates:
            raise RuntimeError(
                "FlashInfer did not bind the requested PrimsTS candidate filter"
            )
        # The bound stages no longer need closures that retain device tensors.
        for engine in (plan, plan._backend):
            engine._candidate_choices = ()
            engine._candidate_build = None
            engine._candidate_sample = None
    return plan
