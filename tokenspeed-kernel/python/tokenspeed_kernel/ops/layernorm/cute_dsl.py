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

"""CuTe DSL RMSNorm and fused residual-add RMSNorm over BF16 rows (SM100, SM103).

``rmsnorm`` and ``fused_add_rmsnorm`` launch one kernel class specialized at
compile time by ``fused``, the hidden size and PDL. Row count, addresses and
``eps`` are runtime arguments, so none of them recompiles.

Layout: a row belongs to one warp up to hidden 3072, two up to 6144 and four
above. Thread ``t`` of a row's ``T`` threads owns the 16-byte vectors (eight
BF16 each) ``g * T + t`` below ``hidden / 8``, so a warp's lanes load adjacent
vectors and only the first lanes own one in a last partial group. A thread
issues all its loads before it uses any, so a row takes one wave of loads and
one of stores whatever the batch. It keeps what it loaded as words and widens
them where it computes: no shared memory stages a row and each vector holds
eight registers (twelve when fused) across the reduction. One-warp rows need no
barrier and share a CTA, a warp each: two rows at hidden 2048 and 2560,
``_WARP_ROWS_PER_CTA`` at the other sizes.

Numerics: FP32 with IEEE round-to-nearest-even adds, multiplies and fused
multiply-adds pinned in PTX (the compiler cannot fuse or reassociate them). A
thread keeps one running sum of squares over its values in vector, then element
order, adding each square by one ``fma.rn.f32``, so the square and its add
round once; a warp sums its lanes by butterfly shuffles with partners 1, 2, 4,
8, 16 lanes apart; a wider row's warps publish their sums and, after the only
barrier, each warp sums them with the same butterfly. Then
``scale = rsqrt.approx(sum / hidden + eps)`` and
``norm = bf16(v * scale * weight)``, rounded once. ``v`` is ``x`` widened; in
the fused kernel it is the FP32 sum ``x + residual``, normalized unrounded
while ``bf16(v)`` becomes the new residual.

The reduction follows the order FlashInfer 0.7.8's default CuTe DSL kernels
write in source at these hidden sizes. A ``-0.0`` weight is multiplied as it
is, where FlashInfer's source first adds its zero weight bias
(``-0.0 + 0.0 = +0.0``), so the sign of a zero output may differ.
"""

from __future__ import annotations

import math
import struct
import threading
from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from tokenspeed_kernel.platform import pdl_enabled

_ALIGN = 16
# BF16 per 16-byte vector.
_VECTOR = 8
# The contract's hidden sizes.
_HIDDEN_STEP = 128
_MAX_HIDDEN = 8192
_SUPPORTED_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# Rows in a CTA whose rows are one warp each; wider rows are their CTA.
_WARP_ROWS_PER_CTA = 4
# One-warp hidden sizes whose CTA holds two rows instead.
_TWO_ROW_HIDDEN = frozenset({2048, 2560})

# (device index, hidden, fused, PDL) -> compiled launch.
_compiled: dict[tuple[int, int, bool, bool], Callable[..., None]] = {}
# cute.compile is expensive and not thread-safe.
_compile_lock = threading.Lock()


def _f32_literal(value: float) -> str:
    """The PTX literal of ``value`` rounded to FP32."""
    return f"0f{struct.unpack('<I', struct.pack('<f', value))[0]:08X}"


def _ptx(results, code, constraints, operands, effects, loc, ip):
    """Emit one inline-PTX block; return its outputs as a ``results`` tuple."""
    kinds = [result.mlir_type for result in results]
    kind = None
    if kinds:
        kind = kinds[0] if len(kinds) == 1 else llvm.StructType.get_literal(kinds)
    value = llvm.inline_asm(
        kind,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        code,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if len(kinds) == 1:
        return (results[0](value),)
    return tuple(
        result(llvm.extractvalue(kinds[i], value, [i], loc=loc, ip=ip))
        for i, result in enumerate(results)
    )


def _fp32(code, operands, loc, ip):
    """One FP32 result of FP32 ``operands``, in PTX so that the compiler
    cannot fuse or reassociate the arithmetic."""
    constraints = "=f" + ",f" * len(operands)
    operands = [Float32(operand) for operand in operands]
    return _ptx((Float32,), code, constraints, operands, False, loc, ip)[0]


@dsl_user_op
def _load_words(address, *, loc=None, ip=None):
    """One 16-byte load as four words. A side effect, so it stays on its
    side of the PDL wait and the stores."""
    code = "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];"
    results = (Int32,) * 4
    return _ptx(results, code, "=r,=r,=r,=r,l", (Int64(address),), True, loc, ip)


@dsl_user_op
def _widen(words, *, loc=None, ip=None):
    """The eight BF16 of a loaded vector in memory order, widened exactly to
    FP32."""
    # A BF16 is the high half of its FP32; a word's low half comes first.
    code = "{ .reg .b32 a, b; shl.b32 a, $2, 16; and.b32 b, $2, 0xffff0000; "
    code += "mov.b32 $0, a; mov.b32 $1, b; }"
    values = []
    for word in words:
        values += _ptx((Float32,) * 2, code, "=f,=f,r", (word,), False, loc, ip)
    return values


@dsl_user_op
def _store_bf16x8(address, values, scale, weights, *, loc=None, ip=None):
    """One 16-byte store of ``bf16(values[i] * scale * weights[i])``, rounded
    once; of ``bf16(values[i])`` when ``scale`` is None."""
    words = []
    for i in range(0, _VECTOR, 2):
        if scale is None:
            code = "cvt.rn.bf16x2.f32 $0, $2, $1;"
            operands = (values[i], values[i + 1])
        else:
            code = "{ .reg .f32 a, b; mul.rn.f32 a, $1, $3; mul.rn.f32 a, a, $4; "
            code += "mul.rn.f32 b, $2, $3; mul.rn.f32 b, b, $5; "
            code += "cvt.rn.bf16x2.f32 $0, b, a; }"
            operands = (values[i], values[i + 1], scale, weights[i], weights[i + 1])
        constraints = "=r" + ",f" * len(operands)
        words += _ptx((Int32,), code, constraints, operands, False, loc, ip)
    code = "st.global.v4.b32 [$0], {$1,$2,$3,$4};"
    operands = (Int64(address), *words)
    _ptx((), code, "l,r,r,r,r,~{memory}", operands, True, loc, ip)


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    return _fp32("add.rn.f32 $0, $1, $2;", (a, b), loc, ip)


@dsl_user_op
def _square_sum(partial, values, *, loc=None, ip=None):
    """``partial`` plus the square of each of eight ``values`` in turn, each
    square and its add rounded once (fused multiply-add)."""
    step = "fma.rn.f32 a, ${0}, ${0}, a; "
    code = "{ .reg .f32 a; mov.f32 a, $1; "
    code += "".join(step.format(i) for i in range(2, _VECTOR + 2))
    code += "mov.f32 $0, a; }"
    return _fp32(code, [partial, *values], loc, ip)


@dsl_user_op
def _inverse_rms(total, eps, hidden, *, loc=None, ip=None):
    """``rsqrt(total / hidden + eps)``; a power-of-two ``hidden`` divides
    exactly by a multiply."""
    if hidden & (hidden - 1):
        mean = f"div.rn.f32 m, $1, {_f32_literal(hidden)};"
    else:
        mean = f"mul.rn.f32 m, $1, {_f32_literal(1.0 / hidden)};"
    code = f"{{ .reg .f32 m; {mean} add.rn.f32 m, m, $2; "
    code += "rsqrt.approx.f32 $0, m; }"
    return _fp32(code, (total, eps), loc, ip)


def _warp_sum(value):
    """Butterfly sum over the warp's 32 lanes, the same bits in every lane."""
    for shift in range(5):
        value = _add(value, cute.arch.shuffle_sync_bfly(value, offset=1 << shift))
    return value


class _RowNorm:
    """RMSNorm of BF16 ``[rows, hidden]`` rows.

    ``other`` is the output of the plain kernel. The ``fused`` kernel reads
    it as the residual, stores the rounded sum there and the norm in ``x``.
    """

    def __init__(self, hidden: int, fused: bool, use_pdl: bool):
        self.hidden = hidden
        self.fused = fused
        self.use_pdl = use_pdl
        self.row_warps = 1 if hidden <= 3072 else 2 if hidden <= 6144 else 4
        self.row_threads = self.row_warps * 32
        self.rows_per_cta = 1
        if self.row_warps == 1:
            two = hidden in _TWO_ROW_HIDDEN
            self.rows_per_cta = 2 if two else _WARP_ROWS_PER_CTA
        # Thread t of a row owns vectors g * row_threads + t: every thread
        # in the full groups, then the first `tail` threads in a last one.
        full, self.tail = divmod(hidden // _VECTOR, self.row_threads)
        self.full = range(full)
        self.last = range(full, full + 1)
        self.groups = full + (self.tail > 0)
        # Bytes between a thread's vectors.
        self.stride = self.row_threads * _VECTOR * 2
        # Vectors a thread loads per group: weight, x and the fused residual.
        self.sources = 3 if fused else 2

    def load(self, words, groups, sources):
        """Issue a thread's loads of ``groups`` from each address."""
        for g in groups:
            for s, source in enumerate(sources[: self.sources]):
                loaded = _load_words(source + g * self.stride)
                for i in range(4):
                    words[(g * self.sources + s) * 4 + i] = loaded[i]

    def widen(self, words, g, s):
        """The eight FP32 a thread loaded for group ``g`` from source ``s``."""
        at = (g * self.sources + s) * 4
        return _widen([words[at + i] for i in range(4)])

    def square_sum(self, words, values, groups, partial, sources):
        """Continue a thread's running sum of squares over ``groups``. The
        fused kernel first adds the residual: it stores the rounded sums
        back and keeps them unrounded in ``values`` for the norm."""
        for g in groups:
            vector = self.widen(words, g, 1)
            if self.fused:
                other = self.widen(words, g, 2)
                vector = [_add(a, b) for a, b in zip(vector, other)]
                at = sources[2] + g * self.stride
                _store_bf16x8(at, vector, None, None)
                for i in range(_VECTOR):
                    values[g * _VECTOR + i] = vector[i]
            partial = _square_sum(partial, vector)
        return partial

    def store(self, words, values, groups, scale, sources):
        """Store a thread's normalized ``groups``: in ``x`` when fused."""
        out = sources[1 if self.fused else 2]
        for g in groups:
            if self.fused:
                vector = [values[g * _VECTOR + i] for i in range(_VECTOR)]
            else:
                vector = self.widen(words, g, 1)
            weights = self.widen(words, g, 0)
            _store_bf16x8(out + g * self.stride, vector, scale, weights)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        other: Int64,
        weight: Int64,
        eps: Float32,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, other, weight, eps, rows).launch(
            grid=(cute.ceil_div(rows, self.rows_per_cta), 1, 1),
            block=(self.rows_per_cta * self.row_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, x: Int64, other: Int64, weight: Int64, eps: Float32, rows: Int32):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane = tid % 32
        thread = tid % self.row_threads
        smem = cutlass.utils.SmemAllocator()
        partials = smem.allocate_tensor(Float32, cute.make_layout(self.row_warps), 16)
        row = Int64(block) * self.rows_per_cta + Int64(tid // self.row_threads)
        # The last CTA of one-warp rows may hold warps past the batch.
        live = row < Int64(rows)
        column = Int64(thread) * (_VECTOR * 2)
        # Byte offsets in int64: rows * hidden * 2 passes 2^31 at prefill sizes.
        offset = row * (self.hidden * 2) + column
        words = cute.make_rmem_tensor((self.groups * self.sources * 4,), Int32)
        values = cute.make_rmem_tensor((self.groups * _VECTOR,), Float32)
        sources = (weight + column, x + offset, other + offset)
        partial = Float32(0.0)
        if cutlass.const_expr(self.use_pdl):
            # The producer may write any operand, the weight included.
            cute.arch.griddepcontrol_wait()
            # A dependent waits for this grid before it reads; let its
            # launch and its own parameter loads overlap this kernel.
            cute.arch.griddepcontrol_launch_dependents()
        if live:
            self.load(words, self.full, sources)
            if cutlass.const_expr(self.tail > 0):
                if thread < self.tail:
                    self.load(words, self.last, sources)
            partial = self.square_sum(words, values, self.full, partial, sources)
            if cutlass.const_expr(self.tail > 0):
                if thread < self.tail:
                    partial = self.square_sum(
                        words, values, self.last, partial, sources
                    )
        total = _warp_sum(partial)
        if cutlass.const_expr(self.row_warps > 1):
            if lane == 0:
                partials[tid // 32] = total
            cute.arch.sync_threads()
            total = Float32(0.0)
            if lane < self.row_warps:
                total = partials[lane]
            total = _warp_sum(total)
        scale = _inverse_rms(total, eps, self.hidden)
        if live:
            self.store(words, values, self.full, scale, sources)
            if cutlass.const_expr(self.tail > 0):
                if thread < self.tail:
                    self.store(words, values, self.last, scale, sources)


def _compiled_launch(key: tuple[int, int, bool, bool]) -> Callable[..., None]:
    """The compiled launch of one (device index, hidden, fused, PDL) key."""
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled
    device, hidden, fused, use_pdl = key
    with _compile_lock:
        compiled = _compiled.get(key)
        if compiled is None:
            if torch.cuda.get_device_capability(device) not in _SUPPORTED_CAPABILITIES:
                raise ValueError("the CuTe DSL RMSNorm kernels run on SM100 and SM103")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "the CuTe DSL RMSNorm kernel compiles on its first call; run "
                    "it once (warm up) before capturing a CUDA graph"
                )
            compiled = cute.compile(
                _RowNorm(hidden, fused, use_pdl),
                Int64(0),
                Int64(0),
                Int64(0),
                Float32(0.0),
                Int32(1),
                cuda.CUstream(0),
            )
            _compiled[key] = compiled
    return compiled


def _launch(
    x: torch.Tensor,
    other: torch.Tensor,
    other_name: str,
    weight: torch.Tensor,
    eps: float,
    *,
    fused: bool,
) -> None:
    """Validate the operands the kernel addresses raw, then launch on ``x``'s
    current stream. ``other`` is the plain output or the fused residual."""
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
    ):
        raise ValueError("x must be a contiguous 2-D BF16 CUDA tensor")
    rows, hidden = x.shape
    if not 0 < hidden <= _MAX_HIDDEN or hidden % _HIDDEN_STEP:
        raise ValueError(
            f"hidden size must be a multiple of {_HIDDEN_STEP} up to {_MAX_HIDDEN}, "
            f"got {hidden}"
        )
    operands = (("weight", weight, (hidden,)), (other_name, other, (rows, hidden)))
    for name, tensor, shape in operands:
        if (
            tensor.shape != shape
            or tensor.dtype != torch.bfloat16
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be a contiguous BF16 {list(shape)} tensor on x's device"
            )
    if not 0.0 < eps < math.inf:
        raise ValueError(f"eps must be a positive finite float, got {eps!r}")
    if rows == 0:
        return
    x_at, other_at, weight_at = x.data_ptr(), other.data_ptr(), weight.data_ptr()
    if (x_at | other_at | weight_at) % _ALIGN:
        raise ValueError(f"x, {other_name} and weight must be 16-byte aligned")
    # Validated contiguous BF16: an operand spans two bytes per element.
    row_bytes = hidden * 2
    size = rows * row_bytes
    # Threads read their vectors before writing any, so the plain output may be x
    # itself; any other overlap would read rows other threads have written.
    gap = abs(x_at - other_at)
    if gap < size and (fused or gap):
        raise ValueError(f"{other_name} overlaps x")
    # Every row reads the whole weight, so a weight inside a written tensor would
    # be read after other rows' stores. The plain kernel only reads x.
    if -row_bytes < weight_at - other_at < size:
        raise ValueError(f"weight overlaps {other_name}, which this call writes")
    if fused and -row_bytes < weight_at - x_at < size:
        raise ValueError("weight overlaps x, which this call writes")
    # cute.compile and the launch target the current device, not the operands'.
    with torch.cuda.device(x.device):
        compiled = _compiled_launch((x.device.index, hidden, fused, pdl_enabled()))
        compiled(
            Int64(x_at),
            Int64(other_at),
            Int64(weight_at),
            Float32(eps),
            Int32(rows),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMSNorm each row: ``out = bf16(x * rsqrt(mean(x^2) + eps) * weight)`` in FP32.

    Args:
        x: Contiguous BF16 ``[rows, hidden]`` CUDA tensor on SM100 or SM103,
            16-byte aligned; ``hidden`` a multiple of 128 up to 8192, any
            ``rows`` including zero.
        weight: Contiguous, 16-byte aligned BF16 ``[hidden]`` on ``x``'s device.
            Under PDL it is read after the wait on the producer kernel, which
            may therefore write it. It may overlap a read-only ``x`` but not
            ``out``, an in-place ``x`` included: rows would read it after other
            rows' stores, so that raises ValueError.
        eps: Positive finite float added to the mean of squares.
        out: Destination shaped and laid out like ``x``; ``x`` itself
            normalizes in place, any other overlap is rejected. None allocates.

    Returns:
        ``out`` (the same object when supplied). Launches on the current stream
        of ``x``'s device, as a PDL dependent where ``pdl_enabled()``. Each
        (device, hidden, PDL) compiles on its first call, which must precede
        CUDA graph capture; later calls are capturable.
    """
    if out is None:
        out = torch.empty_like(x)
    _launch(x, out, "out", weight, eps, fused=False)
    return out


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """Add the residual and RMSNorm the sum, both in place.

    With ``s = x + residual`` in FP32, writes ``residual = bf16(s)`` and
    ``x = bf16(s * rsqrt(mean(s^2) + eps) * weight)``: the norm reads the FP32
    sum, not the rounded residual.

    Args:
        x: As in :func:`rmsnorm`; receives the norm.
        residual: Shaped and laid out like ``x``, not overlapping it; receives
            the rounded sum.
        weight: As in :func:`rmsnorm`, but overlapping neither ``x`` nor
            ``residual``, which are both written.
        eps: As in :func:`rmsnorm`.

    Returns:
        None. Stream, PDL and warmup behave as in :func:`rmsnorm`.
    """
    _launch(x, residual, "residual", weight, eps, fused=True)


__all__ = ["fused_add_rmsnorm", "rmsnorm"]
