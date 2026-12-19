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

"""Optional DeepGEMM BF16 MoE router with fused sqrt-softplus top-k."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from functools import lru_cache

import torch
from tokenspeed_kernel.platform import pdl_enabled, prepare_cuda_toolkit_env
from tokenspeed_kernel.workspace import persistent_workspace_region

# DeepGEMM's own limits.
_MAX_TOKENS = 1 << 20
_MAX_EXPERTS = 512
_MAX_TOPK = 32
_HIDDEN_ALIGNMENT = 256
_EXPERT_ALIGNMENT = 4
# Crossover measured on SM103 and applied across the SM100-family capability
# gate (10.0..10.9): tiny batches below MEGA_GATE_MIN_TOKENS run faster via
# dsv4_linear_fp32 + cuda_sqrt_softplus_topk in CUDA-graph decode, while larger
# batches up to MEGA_GATE_MAX_TOKENS warm and dispatch deep_gemm.bf16_mega_gate.
MEGA_GATE_MIN_TOKENS = 48
MEGA_GATE_MAX_TOKENS = 65536
# Constants of DeepGEMM's sm100_bf16_mega_gate configuration heuristic.
_KERNEL_EXPERT_ALIGNMENT = 128
_KERNEL_BLOCK_K = 64
_KERNEL_MIN_BLOCK_TOKENS = 16
_KERNEL_MAX_BLOCK_TOKENS = 256
_KERNEL_MAX_LOGICAL_CTAS = 64
_KERNEL_MAX_GATE_WARPGROUPS = 7
_KERNEL_TRANSPOSE_COLS_PER_WG = 8
_KERNEL_TOPK_TOKENS_PER_WG = 4

# One candidate configuration: (expert groups, experts per group, MMA CTAs,
# split-K, logical CTAs, CTA groups that fit the SMs).
_Candidate = tuple[int, int, int, int, int, int]


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align(a: int, b: int) -> int:
    return _cdiv(a, b) * b


def _select_wave_block_tokens(num_tokens: int, wg: int) -> int:
    waves = _cdiv(_cdiv(num_tokens, _KERNEL_MAX_BLOCK_TOKENS), wg)
    return min(
        _KERNEL_MAX_BLOCK_TOKENS,
        _align(_cdiv(num_tokens, waves * wg), _KERNEL_MIN_BLOCK_TOKENS),
    )


def _get_num_waves(num_tokens: int, wg: int) -> int:
    block_tokens = _select_wave_block_tokens(num_tokens, wg)
    return _cdiv(_cdiv(num_tokens, block_tokens), wg)


def _mega_gate_candidates(
    hidden: int, num_experts: int, num_sms: int
) -> list[_Candidate]:
    num_aligned_experts = _align(num_experts, _KERNEL_EXPERT_ALIGNMENT)
    candidates: list[_Candidate] = []
    for neg in range(1, num_aligned_experts // _KERNEL_EXPERT_ALIGNMENT + 1):
        if num_aligned_experts % (_KERNEL_EXPERT_ALIGNMENT * neg) != 0:
            continue
        nepg = num_aligned_experts // neg
        if nepg > 256:
            continue
        for nmma in (1, 2):
            if nepg > 128 and nmma != 2:
                continue
            for nsk in (1, 2, 4, 8):
                if hidden % (nsk * _KERNEL_BLOCK_K) != 0 or (nmma == 2 and nsk == 8):
                    continue
                nlc = neg * nmma * nsk
                if nlc > num_sms or nlc >= _KERNEL_MAX_LOGICAL_CTAS:
                    continue
                candidates.append((neg, nepg, nmma, nsk, nlc, num_sms // nlc))
    return candidates


def _mega_gate_heuristic_key(
    num_tokens: int, candidates: list[_Candidate], num_sms: int
) -> tuple[int, int, int, int] | None:
    """The template parameters DeepGEMM compiles for ``num_tokens`` tokens.

    Mirrors the C++ heuristic: ``(num_gate_threads, num_mma_ctas,
    num_split_k, num_expert_groups)``, or None when no candidate fits.
    """
    best_score: tuple[int, int, int, int, int] | None = None
    best: tuple[int, int, int, int, int, int, int] | None = None
    for neg, nepg, nmma, nsk, nlc, wg in candidates:
        block_tokens = _select_wave_block_tokens(num_tokens, wg)
        num_token_blocks = _cdiv(num_tokens, block_tokens)
        launch_sms = min(wg, num_token_blocks) * nlc
        waves = _cdiv(num_token_blocks, wg)
        token_cols = block_tokens // nmma if nepg == 128 else block_tokens
        cols = min(token_cols, 56)

        # Skip a candidate whose doubled logical CTAs cost no extra waves.
        doubling_nlc = nlc * 2
        doubling_free = False
        if doubling_nlc <= num_sms and doubling_nlc < _KERNEL_MAX_LOGICAL_CTAS:
            doubling_wg = num_sms // doubling_nlc
            if nmma == 1 and nsk != 8:
                doubling_free = _get_num_waves(num_tokens, doubling_wg) <= waves + 2
            elif nmma == 2 and nsk == 1 and waves == 1:
                doubling_free = (
                    _select_wave_block_tokens(num_tokens, doubling_wg) == block_tokens
                )
        if doubling_free:
            continue

        score = (cols, launch_sms, nmma, -nsk, -waves)
        if best_score is None or score > best_score:
            best_score = score
            best = (neg, nepg, nmma, nsk, nlc, block_tokens, waves)

    if best is None:
        return None
    neg, nepg, nmma, nsk, nlc, block_tokens, waves = best
    token_cols = block_tokens // nmma if nepg == 128 else block_tokens
    ntu = _cdiv(token_cols, _KERNEL_TRANSPOSE_COLS_PER_WG)
    tku = _cdiv(block_tokens, _KERNEL_TOPK_TOKENS_PER_WG * nlc)

    def _balanced_wg(units: int) -> int:
        return _cdiv(units, _cdiv(units, _KERNEL_MAX_GATE_WARPGROUPS))

    ngw = (
        _KERNEL_MAX_GATE_WARPGROUPS
        if waves > 1
        else max(_balanced_wg(ntu), _balanced_wg(tku))
    )
    return (ngw * 128, nmma, nsk, neg)


def _mega_gate_transition_points(
    max_tokens: int, candidates: list[_Candidate], num_sms: int
) -> list[int]:
    """Return token counts around every heuristic transition point."""
    wave_groups = sorted(
        {wg for *_, wg in candidates}
        | {
            num_sms // (nlc * 2)
            for *_, nlc, _ in candidates
            if nlc * 2 <= num_sms and nlc * 2 < _KERNEL_MAX_LOGICAL_CTAS
        }
    )
    points: set[int] = {1, max_tokens}

    def _add_pair(token_count: int) -> None:
        if 1 <= token_count <= max_tokens:
            points.add(token_count)
        if 1 <= token_count - 1 <= max_tokens:
            points.add(token_count - 1)

    for wg in wave_groups:
        step = _KERNEL_MAX_BLOCK_TOKENS * wg
        max_waves = _cdiv(max_tokens, step)
        for wave_idx in range(max_waves):
            base = wave_idx * step
            _add_pair(base + 1)
            waves = wave_idx + 1
            inner = _KERNEL_MIN_BLOCK_TOKENS * waves * wg
            m = base // inner
            limit = min(max_tokens, base + step) + 1
            while True:
                t = m * inner + 1
                if t > limit:
                    break
                _add_pair(t)
                m += 1
            for block_step in range(
                _KERNEL_MIN_BLOCK_TOKENS,
                _KERNEL_MAX_BLOCK_TOKENS + 1,
                _KERNEL_MIN_BLOCK_TOKENS,
            ):
                if waves == 1:
                    for mult in range(1, wg + 2):
                        t = mult * block_step + 1
                        if t > min(max_tokens, step) + 1:
                            break
                        _add_pair(t)
                _add_pair(waves * wg * block_step + 1)
    return sorted(points)


@lru_cache(maxsize=None)
def mega_gate_warmup_token_counts(
    max_tokens: int,
    *,
    hidden: int,
    num_experts: int,
    num_sms: int,
    min_tokens: int = 1,
) -> tuple[int, ...]:
    """One token count per DeepGEMM ``bf16_mega_gate`` configuration.

    DeepGEMM passes the token count as a runtime argument and specializes only
    on the tuple ``(num_gate_threads, num_mma_ctas, num_split_k,
    num_expert_groups)`` its heuristic picks. Launching once per tuple across
    ``[min_tokens, min(max_tokens, MEGA_GATE_MAX_TOKENS)]`` compiles every
    configuration a served batch can select, so serving launches exact token
    counts without new JIT compilations.

    Args:
        max_tokens: Largest batch a forward can route.
        hidden: Router input width.
        num_experts: Routed expert count.
        num_sms: SM count of the device the router runs on.
        min_tokens: Smallest batch count to warm (inclusive, >= 1).

    Returns:
        Ascending token counts, one per configuration (cached per shape), or
        ``()`` when ``max_tokens < min_tokens``.
    """
    if hidden <= 0 or hidden % _HIDDEN_ALIGNMENT != 0:
        raise ValueError(
            f"hidden must be a positive multiple of {_HIDDEN_ALIGNMENT}, got {hidden}"
        )
    if (
        num_experts <= 0
        or num_experts > _MAX_EXPERTS
        or num_experts % _EXPERT_ALIGNMENT != 0
    ):
        raise ValueError(
            f"num_experts must be in 1..{_MAX_EXPERTS} and divisible by "
            f"{_EXPERT_ALIGNMENT}, got {num_experts}"
        )
    if num_sms <= 0:
        raise ValueError(f"num_sms must be positive, got {num_sms}")
    if min_tokens <= 0:
        raise ValueError(f"min_tokens must be positive, got {min_tokens}")
    if max_tokens <= 0 or max_tokens < min_tokens:
        return ()
    limit = min(max_tokens, MEGA_GATE_MAX_TOKENS)
    candidates = _mega_gate_candidates(hidden, num_experts, num_sms)
    if not candidates:
        return (min_tokens,)
    points = sorted(
        {
            min_tokens,
            *(
                point
                for point in _mega_gate_transition_points(limit, candidates, num_sms)
                if point >= min_tokens
            ),
        }
    )
    first_count: dict[tuple[int, int, int, int], int] = {}
    for token_count in points:
        key = _mega_gate_heuristic_key(token_count, candidates, num_sms)
        if key is not None and key not in first_count:
            first_count[key] = token_count
    return tuple(first_count.values()) or (min_tokens,)


@lru_cache(maxsize=1)
def _api():
    prepare_cuda_toolkit_env()
    import deep_gemm

    if not callable(getattr(deep_gemm, "bf16_mega_gate", None)):
        raise ImportError("Installed DeepGEMM does not expose bf16_mega_gate")
    return deep_gemm


@lru_cache(maxsize=1)
def is_bf16_mega_gate_available() -> bool:
    try:
        _api()
    except (ImportError, OSError):
        return False
    return True


# Process-wide DeepGEMM stream-barrier registry: DeepGEMM caches one barrier per
# (device, cuda_stream) in its C++ state, so we track initialized streams here
# to ensure each stream's first launch runs inside persistent_workspace_region.
_stream_lock = threading.Lock()
_initialized_streams: set[tuple[int, int]] = set()


def _launch_in_stream_workspace(
    device: torch.device, launch: Callable[[], tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``launch`` inside the workspace region on a stream's first call.

    DeepGEMM caches one zeroed score barrier per CUDA stream at the first
    launch on that stream. That launch runs inside the runtime's persistent
    workspace region, so the barrier keeps its address and zeros across a
    memory release instead of pinning an ordinary allocator segment. A capture
    on a stream without that launch fails instead of allocating the barrier
    from the graph's pool.
    """
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    stream_key = (device_index, int(torch.cuda.current_stream(device).cuda_stream))
    if stream_key in _initialized_streams:
        return launch()
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "bf16_mega_gate needs an uncaptured launch on this CUDA stream before "
            "graph capture, so its per-stream barrier is allocated in the "
            "workspace region"
        )
    with _stream_lock:
        if stream_key in _initialized_streams:
            return launch()
        with persistent_workspace_region():
            result = launch()
        _initialized_streams.add(stream_key)
        return result


def bf16_mega_gate(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool,
    routed_scaling_factor: float,
    correction_bias: torch.Tensor | None = None,
    image_bias: torch.Tensor | None = None,
    image_token_mask: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 router GEMM and normalized sqrt-softplus top-k on SM100.

    Args:
        hidden_states: Contiguous BF16 ``[tokens, hidden]`` router input.
        gate_weight: Contiguous BF16 ``[experts, hidden]`` router weight.
        top_k: Experts selected per token.
        renormalize: Must be True; the kernel normalizes the selected weights.
        routed_scaling_factor: Scale applied after normalization.
        correction_bias: Optional selection-only ``[experts]`` bias.
        image_bias: Optional ``[experts]`` selection bias that replaces
            ``correction_bias`` on the rows ``image_token_mask`` marks.
        image_token_mask: Boolean ``[tokens]`` rows taking ``image_bias``.
        out: Optional contiguous FP32 weights and INT64 ids, each
            ``[tokens, top_k]``, written in place, such as MegaMoE's
            symmetric-buffer routing views.

    Returns:
        FP32 ``topk_weights`` and INT64 ``topk_ids``, ``[tokens, top_k]``;
        the ``out`` tensors themselves when given.
    """
    if not renormalize:
        raise ValueError("deep_gemm bf16_mega_gate requires normalized top-k weights")
    if hidden_states.ndim != 2 or gate_weight.ndim != 2:
        raise ValueError("hidden_states and gate_weight must be rank-2 tensors")
    num_tokens, hidden = hidden_states.shape
    num_routed_experts, weight_hidden = gate_weight.shape
    if hidden != weight_hidden or hidden <= 0 or hidden % _HIDDEN_ALIGNMENT != 0:
        raise ValueError(
            "bf16_mega_gate requires matching hidden dims divisible by "
            f"{_HIDDEN_ALIGNMENT}, got {hidden} and {weight_hidden}"
        )
    if (
        num_routed_experts <= 0
        or num_routed_experts > _MAX_EXPERTS
        or num_routed_experts % _EXPERT_ALIGNMENT != 0
    ):
        raise ValueError(
            f"bf16_mega_gate requires 1..{_MAX_EXPERTS} experts divisible by "
            f"{_EXPERT_ALIGNMENT}, got {num_routed_experts}"
        )
    max_top_k = min(num_routed_experts, _MAX_TOPK)
    if not 0 < top_k <= max_top_k:
        raise ValueError(
            f"bf16_mega_gate requires top_k in [1, {max_top_k}], got {top_k}"
        )
    if num_tokens > _MAX_TOKENS:
        raise ValueError(
            f"bf16_mega_gate supports at most {_MAX_TOKENS} tokens, got {num_tokens}"
        )
    if not math.isfinite(routed_scaling_factor):
        raise ValueError("routed_scaling_factor must be finite")
    if (image_bias is None) != (image_token_mask is None):
        raise ValueError("image_bias and image_token_mask must be supplied together")

    device = hidden_states.device
    for tensor in (hidden_states, gate_weight):
        if (
            tensor.dtype != torch.bfloat16
            or tensor.device != device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "hidden_states and gate_weight must be contiguous BF16 tensors "
                "on one CUDA device"
            )
    for name, bias in (
        ("correction_bias", correction_bias),
        ("image_bias", image_bias),
    ):
        if bias is not None and (
            bias.shape != (num_routed_experts,) or bias.device != device
        ):
            raise ValueError(f"{name} must be [{num_routed_experts}] on {device}")
    if image_token_mask is not None and (
        image_token_mask.shape != (num_tokens,)
        or image_token_mask.dtype != torch.bool
        or image_token_mask.device != device
    ):
        raise ValueError(f"image_token_mask must be a [{num_tokens}] bool on {device}")
    if out is not None:
        out_weights, out_ids = out
        for tensor, dtype, name in (
            (out_weights, torch.float32, "weights"),
            (out_ids, torch.int64, "expert IDs"),
        ):
            if (
                tensor.shape != (num_tokens, top_k)
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
                or tensor.device != device
            ):
                raise ValueError(
                    f"out {name} must be contiguous {dtype} "
                    f"[{num_tokens}, {top_k}] on {device}"
                )

    if num_tokens == 0:
        if out is not None:
            return out
        return (
            torch.empty((0, top_k), dtype=torch.float32, device=device),
            torch.empty((0, top_k), dtype=torch.int64, device=device),
        )

    api = _api()
    if api.get_pdl() != pdl_enabled():
        api.set_pdl(pdl_enabled())

    def launch() -> tuple[torch.Tensor, torch.Tensor]:
        """Invoke DeepGEMM ``bf16_mega_gate`` with TokenSpeed routing args."""
        # DeepGEMM takes and returns (ids, weights).
        return api.bf16_mega_gate(
            x=hidden_states,
            weight=gate_weight,
            num_topk=int(top_k),
            use_shared_as_routed=False,
            num_shared_experts=0,
            routed_scaling_factor=float(routed_scaling_factor),
            ep_rank=0,
            scoring_func="sqrtsoftplus",
            mask=None,
            bias=correction_bias,
            image_bias=image_bias,
            image_token_mask=image_token_mask,
            fix_routing_mask=None,
            to_physical_map=None,
            logical_count=None,
            unmapped_topk_idx=None,
            force_random=None,
            out=None if out is None else (out[1], out[0]),
        )

    topk_ids, topk_weights = _launch_in_stream_workspace(device, launch)
    if out is not None:
        return out
    return topk_weights, topk_ids
