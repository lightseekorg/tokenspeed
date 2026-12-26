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

"""Benchmark generators for GLM-5.4's decode monokernels.

One TP8 rank's launches, which no other rank takes part in. The weights are
zeros and unit scales: the kernels' work does not depend on them.
"""

from __future__ import annotations

from typing import Any

import torch
from tokenspeed_kernel.benchmark.generators.dsa import spread_slots, verify_rows
from tokenspeed_kernel.benchmark.graph import PreparedInvocation
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkRequest,
    BenchmarkStatus,
    PreparedBenchmark,
)
from tokenspeed_kernel.platform import PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, load_builtin_kernels
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "prepare_glm_loop_attn_front",
    "prepare_glm_loop_moe_ffn",
    "prepare_glm_loop_repeat_attn",
]

PAGE, WINDOW = 64, 128
_BF16, _FP8 = torch.bfloat16, torch.float8_e4m3fn


def _integers(request: BenchmarkRequest, *names: str) -> list[int]:
    if request.registration is not None or request.solution is not None:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"{request.mode} cases use normal kernel selection",
        )
    values = [request.parameters[name] for name in names]
    if any(type(value) is not int or value < 1 for value in values):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"{request.mode} {', '.join(names)} must be positive integers",
        )
    return values


def _prepared(request: BenchmarkRequest, name: str, invoke: Any) -> PreparedBenchmark:
    return PreparedBenchmark(
        registration=KernelRegistry.get().get_by_name(name),
        invocation=PreparedInvocation(invoke=invoke),
        parameters=dict(request.parameters),
        validation=None,
    )


def _launch(prepare: Any, *args: Any) -> Any:
    load_builtin_kernels()
    try:
        return prepare(*args, torch.device("cuda"))
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error


def _generator(request: BenchmarkRequest) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(request.seed)


def _randn(generator: torch.Generator, *shape: int, dtype=_BF16) -> torch.Tensor:
    return torch.randn(shape, generator=generator, device="cuda").to(dtype)


def _zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device="cuda").zero_()


def _mxfp8(role: str, *shape: int) -> dict[str, torch.Tensor]:
    """A weight and its UE8M0 scale per 32 columns."""
    scale = (*shape[:-1], shape[-1] // 32)
    return {
        role: _zeros(*shape, dtype=_FP8),
        f"{role}_scale": torch.full(scale, 127, dtype=torch.uint8, device="cuda"),
    }


def prepare_glm_loop_attn_front(
    request: BenchmarkRequest, platform: PlatformInfo
) -> PreparedBenchmark:
    """Prepare the attention front of ``rows`` token rows: kind ``"Ib"`` with
    the layer's index, ``"S"`` without."""

    from tokenspeed_kernel.ops.model.glm_loop import monokernel

    (rows,) = _integers(request, "rows")
    kind = request.parameters["kind"]
    if kind not in ("Ib", "S"):
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE, "glm_loop_attn_front kind must be Ib or S"
        )
    launch = _launch(monokernel.prepare_glm_loop_attn_front, kind, rows)
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import dims

    slots = torch.arange(rows, dtype=torch.int64, device="cuda")
    axes = torch.zeros(dims.ROPE, dtype=torch.int64, device="cuda")
    table = _zeros(rows, dims.ROPE, dtype=torch.float32)
    qkv = dims.KV_LORA + dims.Q_LORA + dims.ROPE
    inputs = dict(
        hidden=_randn(_generator(request), rows, dims.HIDDEN),
        **_mxfp8("qkv_a_weight", qkv, dims.HIDDEN),
        q_norm_weight=_zeros(dims.Q_LORA, dtype=_BF16),
        kv_norm_weight=_zeros(dims.KV_LORA, dtype=_BF16),
        **_mxfp8("q_b_weight", dims.Q_LORA, dims.Q_LORA),
        w_kc=_zeros(dims.HEADS, dims.KV_LORA, dims.NOPE, dtype=_BF16).transpose(1, 2),
        positions=slots.expand(3, rows).contiguous(),
        rope_axes=axes,
        cos_sin_cache=table,
        write_slots=slots,
        kv_cache=_zeros(1, PAGE, dims.KV_LORA + dims.ROPE, dtype=_BF16),
    )
    if kind == "Ib":
        inputs.update(
            **_mxfp8(
                "index_q_weight", dims.INDEX_HEADS * dims.INDEX_HEAD_DIM, dims.Q_LORA
            ),
            index_wk=_zeros(
                dims.INDEX_HEAD_DIM + dims.INDEX_HEADS, dims.HIDDEN, dtype=_BF16
            ),
            index_norm_weight=_zeros(dims.INDEX_HEAD_DIM, dtype=torch.float32),
            index_norm_bias=_zeros(dims.INDEX_HEAD_DIM, dtype=torch.float32),
            index_cos_sin_cache=table,
            index_rope_axes=axes,
            index_write_slots=slots,
            index_cache=_zeros(1, PAGE * (dims.INDEX_HEAD_DIM + 4), dtype=torch.uint8),
        )
    # The launch names a scale after its projection, not after the weight.
    inputs = {k.replace("_weight_scale", "_scale"): v for k, v in inputs.items()}

    def invoke() -> object:
        return monokernel.glm_loop_attn_front_decode(launch, inputs)

    return _prepared(request, launch.decode.name, invoke)


def prepare_glm_loop_moe_ffn(
    request: BenchmarkRequest, platform: PlatformInfo
) -> PreparedBenchmark:
    """Prepare the router and the routed and shared experts of ``rows`` rows."""

    from tokenspeed_kernel.ops.model.glm_loop import monokernel

    (rows,) = _integers(request, "rows")
    launch = _launch(monokernel.prepare_glm_loop_moe_ffn, rows)
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import dims

    generator = _generator(request)
    inputs = dict(
        **_mxfp8("w13", dims.EXPERTS, 2 * dims.ROUTED_INTER, dims.HIDDEN),
        **_mxfp8("w2", dims.EXPERTS, dims.HIDDEN, dims.ROUTED_INTER),
        **_mxfp8("shared_w13", 2 * dims.SHARED_INTER, dims.HIDDEN),
        **_mxfp8("shared_w2", dims.HIDDEN, dims.SHARED_INTER),
        hidden=_randn(generator, rows, dims.HIDDEN),
        router_weight=_randn(generator, dims.EXPERTS, dims.HIDDEN).div_(64),
        router_bias=_zeros(dims.EXPERTS, dtype=torch.float32),
    )

    def invoke() -> object:
        return monokernel.glm_loop_moe_ffn_decode(launch, inputs)

    return _prepared(request, launch.decode.name, invoke)


def prepare_glm_loop_repeat_attn(
    request: BenchmarkRequest, platform: PlatformInfo
) -> PreparedBenchmark:
    """Prepare a repeat visit's attention: every row reads 2048 keys spread
    over its history and the newest ``WINDOW`` keys."""

    from tokenspeed_kernel.ops.model.glm_loop import monokernel

    batch, q_len, length = _integers(
        request, "batch", "q_len_per_req", "sequence_length"
    )
    load_builtin_kernels()
    signature = format_signature(h=dense_tensor_format(_BF16))
    try:
        kernel = select_kernel(
            "monokernel",
            "glm_loop_repeat_attn_decode",
            signature,
            platform=platform,
            traits={"rows": batch * q_len},
        )
    except NoKernelFoundError as error:
        raise BenchmarkCaseError(BenchmarkStatus.NOT_APPLICABLE, str(error)) from error
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import dims

    if length < dims.INDEX_TOP_K:
        raise BenchmarkCaseError(
            BenchmarkStatus.INVALID_CASE,
            f"glm_loop_repeat_attn sequence_length must be at least {dims.INDEX_TOP_K}",
        )
    requests, lens = verify_rows(batch, q_len, length, device="cuda")
    history = spread_slots(
        lens, requests, topk=dims.INDEX_TOP_K, region_slots=length, device="cuda"
    )
    newest = (requests * length + lens).unsqueeze(1)
    back = WINDOW - torch.arange(dims.WINDOW_SLOTS, dtype=torch.int32, device="cuda")
    recent = torch.where(back > 0, newest - back, -1), torch.full_like(lens, WINDOW)
    generator = _generator(request)
    cache = _randn(generator, batch * length, dims.KV_LORA + dims.ROPE)
    query = _randn(generator, batch * q_len, dims.HEADS, dims.KV_LORA + dims.ROPE)
    weight = _randn(generator, dims.HEADS, dims.VALUE, dims.KV_LORA)

    def invoke() -> object:
        return monokernel.glm_loop_repeat_attn_decode(
            query,
            (cache, *history),
            (cache, *recent),
            weight,
            softmax_scale=1 / 16,
        )

    return _prepared(request, kernel.name, invoke)
