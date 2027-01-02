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

import torch
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._tiles import (
    MAX_QUERY_TILE as MAX_QUERY_TILE,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._tiles import (
    TWO_WAVE_KEYS as TWO_WAVE_KEYS,
)
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._tiles import (
    query_rows_per_tile,
)

PACKED_TWO_WAVE_KEYS = 2 * TWO_WAVE_KEYS
MIN_KEY_ROWS = 2049
# Power-of-two plans must fit the 24-bit candidate count even for tied keys.
MAX_KEY_ROWS = 1 << 23
CANDIDATE_MAX_FACTOR = 18


def query_tile_limit(
    key_capacity: int, logits_dtype: torch.dtype, index_k_format: str, *, num_sms: int
) -> int:
    """Return the query tile bound shared by warmup and both launch paths."""
    return query_rows_per_tile(
        key_capacity, index_k_format, logits_dtype.itemsize, num_sms
    )


def serving_candidate_factor(
    tile: int, index_k_format: str, logits_dtype: torch.dtype, *, key_capacity: int
) -> int:
    """Choose the candidate capacity for the configured score format."""
    if index_k_format == "mxfp4" and logits_dtype == torch.bfloat16:
        record_bytes = 4 if key_capacity <= 65536 and tile > 2048 else 8
        records = (256 << 20) // (tile * record_bytes) - 8
        return min(24, records // 2048)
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

    Include the final hardware-specific tile even when it is not a power of two.
    Preparing the plan compiles each stage before the first launch.
    """
    # The first wide-index bucket covers larger physical key pools too.
    max_keys = min(max_keys, 1 << 21)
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
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    for key_exp in range((MIN_KEY_ROWS - 1).bit_length(), max_keys.bit_length()):
        capacity = 1 << key_exp
        bounds_to_warm = [None]
        if mxfp4 and logits_dtype == torch.bfloat16:
            bounds_to_warm.extend(
                bound
                for bound in (TWO_WAVE_KEYS, PACKED_TWO_WAVE_KEYS)
                if capacity > bound
            )
        for max_row_keys in bounds_to_warm:
            limit = min(
                max_tile,
                query_tile_limit(
                    TWO_WAVE_KEYS if max_row_keys is not None else capacity,
                    logits_dtype,
                    index_k_format,
                    num_sms=num_sms,
                ),
            )
            for tile_exp in range(3, (limit - 1).bit_length() + 1):
                tile = min(1 << tile_exp, limit)
                if max_row_keys is not None and tile < 1024:
                    continue
                prepare_kimi_prefill(
                    q[:tile],
                    keys[:capacity],
                    scales[:capacity],
                    weights[:tile],
                    bounds[:tile],
                    bounds[:tile],
                    out[:tile],
                    logits_dtype=logits_dtype,
                    max_row_keys=max_row_keys,
                    enable_pdl=enable_pdl,
                    candidate_max_factor=serving_candidate_factor(
                        tile, index_k_format, logits_dtype, key_capacity=capacity
                    ),
                    query_scales=None if query_scales is None else query_scales[:tile],
                )


def select_prefill_backend(
    tile_rows: int,
    key_capacity: int,
    *,
    mxfp4: bool,
    logits_dtype: torch.dtype,
    enable_primsts: bool,
) -> str:
    """Return the filter for a prepared query tile and its KV capacity."""
    if not enable_primsts:
        return "cutedsl"
    if mxfp4:
        if logits_dtype == torch.bfloat16 and (
            tile_rows > 1024
            or (tile_rows == 1024 and (key_capacity == 131072 or key_capacity > 262144))
        ):
            return "primsts"
    elif (
        tile_rows == 1024
        and logits_dtype == torch.float32
        and 65536 <= key_capacity <= 262144
    ):
        return "primsts"
    return "cutedsl"


def _primsts_enabled() -> bool:
    value = os.environ.get("TOKENSPEED_THROWAWAY_PRIMSTS", "0")
    if value not in ("0", "1"):
        raise ValueError("TOKENSPEED_THROWAWAY_PRIMSTS must be 0 or 1")
    return value == "1"


def validate_prefill_throwaway_backend() -> None:
    """Validate backend selection and load the prefill dependencies at startup."""
    _primsts_enabled()
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.api import (  # noqa: F401
        ThrowawayTopK,
    )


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
    max_row_keys: int | None = None,
):
    """Prepare top-2048 selection over each query's [start, end) key range.

    MXFP4 uses packed E2M1 and separate query scales. FP8 folds query
    scales into the weights. Each run writes int32 indices to out.
    Reacquire borrowed candidate storage before reuse. max_row_keys bounds
    sampling only, leaving the full key range available for recovery.
    """
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.kernels.selective_topk.prefill.api import (
        ThrowawayTopK,
    )

    mxfp4 = query_scales is not None
    native_mxfp4 = mxfp4 and logits_dtype == torch.bfloat16
    policy = {"candidate_max_factor": candidate_max_factor}
    if native_mxfp4:
        if len(q) >= 1024:
            policy.update(
                kv_pairing=True, shared_kv_queries=True, prepare_kv_scales=True
            )
        elif len(keys) <= TWO_WAVE_KEYS:
            policy.update(prepare_kv_scales=True)
        if len(keys) <= 65536:
            minimum = 128 if len(q) <= 2048 or len(keys) <= 8192 else 512
            policy.update(samples=max(minimum, len(keys) // 64), sigma=4.25)
        elif len(keys) <= TWO_WAVE_KEYS or (
            max_row_keys is not None and max_row_keys <= TWO_WAVE_KEYS
        ):
            # Keep a wider margin as the expected number of sampled winners falls.
            policy.update(samples=1024, sigma=4.5 if len(keys) <= 131072 else 5.0)

    if native_mxfp4 and q.shape[1] != 32:
        raise ValueError("Kimi MXFP4 prefill requires 32 query heads")
    backend = select_prefill_backend(
        len(q),
        len(keys),
        mxfp4=mxfp4,
        logits_dtype=logits_dtype,
        enable_primsts=_primsts_enabled(),
    )
    if candidate_workspace is not None:
        policy["candidate_workspace"] = candidate_workspace
    plan = ThrowawayTopK(
        q,
        keys,
        weights,
        starts,
        ends,
        k_scale=key_scales,
        q_scale=query_scales,
        out=out,
        top_k=2048,
        backend=backend,
        compression_ratio=1,
        logits_dtype=logits_dtype,
        math_mode="native_bf16" if logits_dtype == torch.bfloat16 else "relu_strict",
        pdl=enable_pdl,
        _filter_config=policy,
    )
    if plan.resolved_backend != backend:
        raise RuntimeError(f"Requested {backend} prefill, got {plan.resolved_backend}")
    if backend == "primsts" and native_mxfp4:
        if not plan.prims_mxfp4:
            raise RuntimeError("The prefill plan did not bind the PrimsTS MXFP4 filter")
    elif backend == "primsts":
        if not plan._prims_banked_candidates:
            raise RuntimeError(
                "The prefill plan did not bind the requested PrimsTS candidate filter"
            )
        # The bound stages no longer need closures that retain device tensors.
        plan._candidate_choices = ()
        plan._candidate_build = None
        plan._candidate_sample = None
    return plan
