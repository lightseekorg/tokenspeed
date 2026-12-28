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

"""Gluon argmax kernels optimized for AMD GFX950 sampling."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
from tokenspeed_kernel_amd._scratch import warmed_stream_scratch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

__all__ = [
    "launch_gluon_argmax_gfx950",
    "launch_gluon_vocab_parallel_argmax_keys_gfx950",
    "supports_gluon_argmax_gfx950",
]

cdna4 = gl.amd.cdna4

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_OUT_DTYPES = (torch.int32, torch.int64)
_MIN_GLUON_VOCAB_SIZE = 4096
_INT32_MAX = gl.constexpr(2**31 - 1)


@gluon.jit
def _argmax_combine(value1, index1, value2, index2):
    take1 = (value1 > value2) | ((value1 == value2) & (index1 < index2))
    value = gl.where(take1, value1, value2)
    index = gl.where(take1, index1, index2)
    return value, index


@gluon.jit
def _normalize_argmax_sentinel(value, index):
    return gl.where((index == _INT32_MAX) | (value != value), -1, index)


@gluon.jit
def _store_argmax(out, row, out_stride, best_val, best_idx, vocab_offset, KEYS):
    """Store a row's index, or with ``KEYS`` its vocab-parallel argmax key:
    the ordered bits of its value above ``0xFFFFFFFF - (index +
    vocab_offset)``, so int64 MAX over shards picks the largest value and the
    lowest global index (``vocab_parallel_argmax_keys``); ``INT64_MIN`` for a
    row without a non-NaN value."""
    best_idx = _normalize_argmax_sentinel(best_val, best_idx)
    if KEYS:
        bits = best_val.to(gl.int32, bitcast=True)
        bits = gl.where(best_val == 0.0, 0, bits)
        ordered = gl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(gl.int64)
        index = best_idx.to(gl.int64) + vocab_offset
        key = (ordered << 32) | (0xFFFFFFFF - index)
        key = gl.where(best_idx < 0, -0x7FFFFFFFFFFFFFFF - 1, key)
        gl.store(out + row * out_stride, key)
    else:
        gl.store(out + row * out_stride, best_idx.to(out.dtype.element_ty))


@gluon.constexpr_function
def _argmax_layout(NUM_WARPS: gl.constexpr, LOAD_ELEMS: gl.constexpr):
    return gl.BlockedLayout([LOAD_ELEMS], [64], [NUM_WARPS], [0])


@gluon.jit
def _argmax_row_logits(logits, row, stride_m: gl.constexpr):
    # Rows times the row stride reaches 2^31 elements (sooner in bytes, the
    # unit of the buffer-load offset) at a few thousand rows of a wide
    # vocabulary, so advance the base pointer in int64 once per program; the
    # column offsets within a row stay int32.
    return logits + row.to(gl.int64) * stride_m


@gluon.jit
def _argmax_fixed_block_size_tile(
    row_logits,
    start,
    N: gl.constexpr,
    BLOCK: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    SANITIZE_NAN: gl.constexpr,
):
    offs = gl.arange(0, BLOCK, layout=_argmax_layout(gl.num_warps(), LOAD_ELEMS))
    cols = start + offs
    mask = cols < N
    vals = cdna4.buffer_load(
        row_logits,
        cols,
        mask=mask,
        other=-float("inf"),
        # Each logit is read once: non-temporal (`nt`) loads, 10-30% faster
        # at 32-256 rows of a 248320-wide vocabulary on MI350X.
        cache=".cg",
    ).to(gl.float32)
    if SANITIZE_NAN:
        mask = mask & (vals == vals)
        vals = gl.where(mask, vals, -float("inf"))
    indices = gl.where(mask, cols.to(gl.int32), _INT32_MAX)
    return gl.reduce((vals, indices), axis=0, combine_fn=_argmax_combine)


@gluon.jit(do_not_specialize=("vocab_offset",))
def gluon_argmax_gfx950(
    logits,
    out,
    stride_m: gl.constexpr,
    out_stride: gl.constexpr,
    N: gl.constexpr,
    BLOCK: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    vocab_offset,
    KEYS: gl.constexpr,
):
    row = gl.program_id(0)
    row_logits = _argmax_row_logits(logits, row, stride_m)
    best_val = gl.full((), -float("inf"), gl.float32)
    best_idx = gl.full((), _INT32_MAX, gl.int32)

    for start in range(0, N, BLOCK):
        tile_val, tile_idx = _argmax_fixed_block_size_tile(
            row_logits, start, N, BLOCK, LOAD_ELEMS, True
        )
        best_val, best_idx = _argmax_combine(best_val, best_idx, tile_val, tile_idx)

    _store_argmax(out, row, out_stride, best_val, best_idx, vocab_offset, KEYS)


@gluon.jit(do_not_specialize=("vocab_offset",))
def gluon_argmax_split_fixed_block_gfx950(
    logits,
    partial_values,
    partial_indices,
    counters,
    out,
    stride_m: gl.constexpr,
    out_stride: gl.constexpr,
    N: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
    BLOCK: gl.constexpr,
    REDUCE_BLOCK: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    vocab_offset,
    KEYS: gl.constexpr,
):
    row = gl.program_id(0)
    split = gl.program_id(1)
    tile_val, tile_idx = _argmax_fixed_block_size_tile(
        _argmax_row_logits(logits, row, stride_m),
        split * BLOCK,
        N,
        BLOCK,
        LOAD_ELEMS,
        True,
    )
    partial_offset = row * NUM_SPLITS + split
    gl.store(partial_values + partial_offset, tile_val)
    gl.store(partial_indices + partial_offset, tile_idx)

    old = gl.atomic_add(counters + row, 1, sem="acq_rel", scope="gpu")
    if old == NUM_SPLITS - 1:
        offs = gl.arange(0, REDUCE_BLOCK, layout=_argmax_layout(gl.num_warps(), 1))
        mask = offs < NUM_SPLITS
        base = row * NUM_SPLITS + offs
        vals = gl.load(
            partial_values + base, mask=mask, other=-float("inf"), volatile=True
        )
        indices = gl.load(partial_indices + base, mask=mask, other=_INT32_MAX)
        best_val, best_idx = gl.reduce(
            (vals, indices), axis=0, combine_fn=_argmax_combine
        )
        _store_argmax(out, row, out_stride, best_val, best_idx, vocab_offset, KEYS)
        gl.store(counters + row, 0)


@gluon.jit
def _argmax_fixed_split_count_tile(
    row_logits,
    start,
    N: gl.constexpr,
    CHUNK_SIZE: gl.constexpr,
    BLOCK: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
):
    offs = gl.arange(0, BLOCK, layout=_argmax_layout(gl.num_warps(), LOAD_ELEMS))
    cols = start + offs
    mask = (offs < CHUNK_SIZE) & (cols < N)
    vals = cdna4.buffer_load(
        row_logits,
        cols,
        mask=mask,
        other=-float("inf"),
        # Each logit is read once: non-temporal (`nt`) loads, 10-30% faster
        # at 32-256 rows of a 248320-wide vocabulary on MI350X.
        cache=".cg",
    ).to(gl.float32)
    mask = mask & (vals == vals)
    vals = gl.where(mask, vals, -float("inf"))
    indices = gl.where(mask, cols.to(gl.int32), _INT32_MAX)
    return gl.reduce((vals, indices), axis=0, combine_fn=_argmax_combine)


@gluon.jit(do_not_specialize=("vocab_offset",))
def gluon_argmax_split_fixed_count_gfx950(
    logits,
    partial_values,
    partial_indices,
    counters,
    out,
    stride_m: gl.constexpr,
    out_stride: gl.constexpr,
    N: gl.constexpr,
    CHUNK_SIZE: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
    REDUCE_BLOCK: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    vocab_offset,
    KEYS: gl.constexpr,
):
    row = gl.program_id(0)
    split = gl.program_id(1)
    tile_val, tile_idx = _argmax_fixed_split_count_tile(
        _argmax_row_logits(logits, row, stride_m),
        split * CHUNK_SIZE,
        N,
        CHUNK_SIZE,
        BLOCK,
        LOAD_ELEMS,
    )
    partial_offset = row * NUM_SPLITS + split
    gl.store(partial_values + partial_offset, tile_val)
    gl.store(partial_indices + partial_offset, tile_idx)

    old = gl.atomic_add(counters + row, 1, sem="acq_rel", scope="gpu")
    if old == NUM_SPLITS - 1:
        offs = gl.arange(0, REDUCE_BLOCK, layout=_argmax_layout(gl.num_warps(), 1))
        base = row * NUM_SPLITS + offs
        vals = gl.load(partial_values + base, volatile=True)
        indices = gl.load(partial_indices + base)
        best_val, best_idx = gl.reduce(
            (vals, indices), axis=0, combine_fn=_argmax_combine
        )
        _store_argmax(out, row, out_stride, best_val, best_idx, vocab_offset, KEYS)
        gl.store(counters + row, 0)


def _validate_argmax_out(logits: torch.Tensor, out: torch.Tensor) -> None:
    if out.shape != (logits.shape[0],):
        raise ValueError(
            f"out must have shape (M,)={(logits.shape[0],)}, got {tuple(out.shape)}"
        )
    if out.dtype not in _SUPPORTED_OUT_DTYPES:
        raise ValueError(f"out must be int32 or int64; got {out.dtype}")
    if out.device != logits.device:
        raise ValueError("out must be on the same device as logits")


def _argmax_torch_fallback(
    logits: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is not None:
        _validate_argmax_out(logits, out)
    result = torch.argmax(logits, dim=-1)
    if out is not None:
        out.copy_(result)
        return out
    return result


def supports_gluon_argmax_gfx950(logits: torch.Tensor) -> bool:
    """Whether the Gluon kernels take ``logits`` (FP16/BF16/FP32 ``[M, N]``
    on the GPU, unit column stride, ``N >= 4096``)."""
    return _supports_gluon(logits)


def _supports_gluon(logits: torch.Tensor) -> bool:
    if logits.dim() != 2 or not logits.is_cuda:
        return False
    if logits.dtype not in _SUPPORTED_DTYPES:
        return False
    if logits.shape[1] < _MIN_GLUON_VOCAB_SIZE:
        return False
    if logits.stride(1) != 1:
        return False
    return True


def _get_atomic_scratch(
    M: int, num_splits: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    partial_values = warmed_stream_scratch(
        ("argmax_partial_values", M, num_splits),
        device,
        lambda: torch.empty((M, num_splits), dtype=torch.float32, device=device),
    )
    partial_indices = warmed_stream_scratch(
        ("argmax_partial_indices", M, num_splits),
        device,
        lambda: torch.empty((M, num_splits), dtype=torch.int32, device=device),
    )
    counters = warmed_stream_scratch(
        ("argmax_counters", M, num_splits),
        device,
        lambda: torch.zeros((M,), dtype=torch.int32, device=device),
    )
    return partial_values, partial_indices, counters


def _load_elements_per_thread(dtype: torch.dtype) -> int:
    return 128 // torch.finfo(dtype).bits


# Row tiers of :func:`_select_config`. Up to ``_SPLIT_MAX_ROWS`` rows a row's
# vocabulary is split over several programs that publish partial results.
# A wide vocabulary splits up to ``_WIDE_SPLIT_MAX_ROWS`` rows. Larger
# batches use one program per row, which reduces it in ``_ROW_BLOCK`` tiles.
#
# Rows up to which a wide vocabulary is cut into a fixed number of splits,
# the least width that counts as wide there, and the splits of one row and
# of two to ``_FIXED_SPLIT_MAX_ROWS`` rows.
_FIXED_SPLIT_MAX_ROWS = 4
_FIXED_SPLIT_MIN_VOCAB = 65536
_FIXED_SPLITS_ONE_ROW = 32
_FIXED_SPLITS = 16
# Split width, and the rows up to which every vocabulary uses it.
_SPLIT_BLOCK = 16384
_NARROW_SPLIT_MAX_ROWS = 32
# Vocabularies of ``_WIDE_VOCAB`` columns or more double the split width past
# ``_NARROW_SPLIT_MAX_ROWS`` rows, which halves the programs of a row.
_WIDE_VOCAB = 180000
_WIDE_SPLIT_BLOCK = 2 * _SPLIT_BLOCK
# Rows up to which every vocabulary splits, and up to which a wide one does.
# Measured on MI350X at 248320 columns: wide splits beat one program per row
# by 1.5x at 65-128 rows and lost by 1.2x at 256 rows, so the wide tier ends
# at 128 rows.
_SPLIT_MAX_ROWS = 64
_WIDE_SPLIT_MAX_ROWS = 128
# Tile width of the one-program-per-row path.
_ROW_BLOCK = 8192
# Warps of a program on every path.
_NUM_WARPS = 4


class _ArgmaxConfig(NamedTuple):
    """Gluon launch config of an argmax.

    ``block`` is the physical tile width and ``num_warps`` the wave grouping.
    ``use_split`` selects a split-atomic path. When ``fixed_split_count`` is
    set, ``block`` is the power-of-two tile width for each derived chunk.
    """

    block: int
    num_warps: int
    use_split: bool
    fixed_split_count: int | None


def _select_config(M: int, N: int) -> _ArgmaxConfig:
    """Return Gluon launch config for ``M x N`` logits."""
    if M <= _FIXED_SPLIT_MAX_ROWS and N >= _FIXED_SPLIT_MIN_VOCAB:
        num_splits = _FIXED_SPLITS_ONE_ROW if M == 1 else _FIXED_SPLITS
        block = triton.next_power_of_2(triton.cdiv(N, num_splits))
        return _ArgmaxConfig(block, _NUM_WARPS, True, num_splits)
    if M <= _NARROW_SPLIT_MAX_ROWS:
        return _ArgmaxConfig(_SPLIT_BLOCK, _NUM_WARPS, True, None)
    wide = N >= _WIDE_VOCAB
    if M <= _SPLIT_MAX_ROWS or (wide and M <= _WIDE_SPLIT_MAX_ROWS):
        block = _WIDE_SPLIT_BLOCK if wide else _SPLIT_BLOCK
        return _ArgmaxConfig(block, _NUM_WARPS, True, None)
    return _ArgmaxConfig(_ROW_BLOCK, _NUM_WARPS, False, None)


def _split_count(M: int, N: int) -> int | None:
    """Partial results per row that :func:`_select_config` needs, or ``None``.

    ``None`` means one program reduces each row and needs no scratch.
    """
    config = _select_config(M, N)
    if config.fixed_split_count is not None:
        return config.fixed_split_count
    return triton.cdiv(N, config.block) if config.use_split else None


# The first row count of each :func:`_select_config` tier: one row, then the
# row after each tier's last. Startup warmup compiles the launch of each.
_SELECT_TIER_ROWS = (
    1,
    2,
    _FIXED_SPLIT_MAX_ROWS + 1,
    _NARROW_SPLIT_MAX_ROWS + 1,
    _SPLIT_MAX_ROWS + 1,
    _WIDE_SPLIT_MAX_ROWS + 1,
)


class _ArgmaxLaunch(NamedTuple):
    """One argmax launch: ``kernel[grid](*args, **kwargs)``."""

    kernel: Any
    grid: tuple[int, ...]
    args: tuple[torch.Tensor, ...]
    kwargs: dict[str, int]


def _argmax_launch(
    logits: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    scratch: tuple[torch.Tensor, ...],
    vocab_offset: int | None,
) -> _ArgmaxLaunch:
    """Return the kernel, grid and launch arguments of ``rows`` rows.

    Args:
        logits: Logits ``[M, N]``. Their dtype, row stride and width select
            the kernel and its compile-time values. A launch needs
            ``M >= rows``. A compile-only warmup reads no row, so its
            ``rows`` may exceed ``M``.
        out: INT32 or INT64 destination of the row indices, or with
            ``vocab_offset`` INT64 of the rows' keys. Its dtype and stride are
            compile-time values of the kernel.
        rows: Row count of the launch. It selects the kernel and its tile.
        scratch: Empty when ``_split_count(rows, N)`` is None, which is the
            one-program-per-row kernel. Otherwise the split kernels' three
            tensors in this order: FP32 partial maxima ``[rows, splits]``,
            INT32 partial indices ``[rows, splits]`` and the zero-filled
            INT32 per-row counter ``[rows]``. The kernels count the finished
            programs of a row in it and restore the zeros.
        vocab_offset: None for indices; otherwise the global index of
            column 0, and the launch writes vocab-parallel argmax keys.

    Returns:
        The Gluon kernel, its launch grid, its tensor arguments and its
        keyword arguments.
    """
    N = logits.shape[1]
    config = _select_config(rows, N)
    load_elems = _load_elements_per_thread(logits.dtype)
    common = dict(
        stride_m=logits.stride(0),
        out_stride=out.stride(0),
        N=N,
        LOAD_ELEMS=load_elems,
        vocab_offset=0 if vocab_offset is None else vocab_offset,
        KEYS=vocab_offset is not None,
        num_warps=config.num_warps,
    )
    if config.fixed_split_count is not None:
        return _ArgmaxLaunch(
            kernel=gluon_argmax_split_fixed_count_gfx950,
            grid=(rows, config.fixed_split_count),
            args=(logits, *scratch, out),
            kwargs=dict(
                **common,
                CHUNK_SIZE=triton.cdiv(N, config.fixed_split_count),
                BLOCK=config.block,
                NUM_SPLITS=config.fixed_split_count,
                REDUCE_BLOCK=config.fixed_split_count,
            ),
        )
    if config.use_split:
        num_splits = triton.cdiv(N, config.block)
        return _ArgmaxLaunch(
            kernel=gluon_argmax_split_fixed_block_gfx950,
            grid=(rows, num_splits),
            args=(logits, *scratch, out),
            kwargs=dict(
                **common,
                NUM_SPLITS=num_splits,
                BLOCK=config.block,
                REDUCE_BLOCK=triton.next_power_of_2(num_splits),
            ),
        )
    return _ArgmaxLaunch(
        kernel=gluon_argmax_gfx950,
        grid=(rows,),
        args=(logits, out),
        kwargs=dict(**common, BLOCK=config.block),
    )


def _warm_argmax_variants(logits: torch.Tensor, out_stride: int) -> None:
    """Compile what any row count and either output dtype launch for ``logits``.

    The row count picks the kernel and its tile. The logits dtype of a model
    is fixed, but the output dtype is the caller's: one server launches both
    the greedy sampler's INT32 token buffer and the INT64 output that callers
    without a buffer get. They are different signatures. Without this warmup
    the first batch of a new size, or the first call of the other caller,
    compiles on the forward thread.

    The output stride is a compile-time value of the kernels too. Each dtype
    is compiled for ``out_stride``, the stride of the caller's buffer, and for
    the unit stride of the output that callers without a buffer get.
    """
    N = logits.shape[1]
    out_strides = sorted({1, out_stride})
    for rows in _SELECT_TIER_ROWS:
        splits = _split_count(rows, N)
        scratch = (
            ()
            if splits is None
            else (
                torch.empty((rows, splits), dtype=torch.float32, device=logits.device),
                torch.empty((rows, splits), dtype=torch.int32, device=logits.device),
                torch.empty((rows,), dtype=torch.int32, device=logits.device),
            )
        )
        for dtype in _SUPPORTED_OUT_DTYPES:
            for stride in out_strides:
                out = torch.empty_strided(
                    (rows,), (stride,), dtype=dtype, device=logits.device
                )
                launch = _argmax_launch(logits, out, rows, scratch, None)
                launch.kernel.warmup(
                    *launch.args, **launch.kwargs, grid=(1,)
                )._init_handles()


def launch_gluon_argmax_gfx950(
    logits: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    warm_variants: bool,
) -> torch.Tensor:
    """Row-wise argmax of ``logits`` into ``out`` (int32 or int64).

    Inputs the Gluon kernels do not support take ``torch.argmax``.

    Args:
        logits: Logits ``[M, N]``. The Gluon kernels take FP16, BF16 or FP32
            rows with unit column stride and ``N >= 4096`` on the GPU.
        out: Optional INT32 or INT64 destination ``[M]`` on the logits'
            device.
        warm_variants: Also compile, without launching, every kernel and tile
            that other row counts and the other output dtype select, at the
            stride of ``out`` and at unit stride
            (:func:`_warm_argmax_variants`).

    Returns:
        ``out`` when given; otherwise a new INT64 tensor ``[M]``.
    """
    if out is not None:
        _validate_argmax_out(logits, out)

    if not _supports_gluon(logits):
        return _argmax_torch_fallback(logits, out=out)

    M, N = logits.shape
    if out is None:
        out = torch.empty((M,), dtype=torch.int64, device=logits.device)
    if M == 0:
        return out

    if warm_variants:
        _warm_argmax_variants(logits, out.stride(0))
    splits = _split_count(M, N)
    scratch = () if splits is None else _get_atomic_scratch(M, splits, logits.device)
    launch = _argmax_launch(logits, out, M, scratch, None)
    launch.kernel[launch.grid](*launch.args, **launch.kwargs)
    return out


def _warm_vocab_parallel_argmax_keys_variants(
    logits: torch.Tensor, vocab_offset: int
) -> None:
    """Compile the key launch of every row tier for ``logits``, as
    :func:`_warm_argmax_variants` does for the indices (contiguous INT64 keys)."""
    for rows in _SELECT_TIER_ROWS:
        splits = _split_count(rows, logits.shape[1])
        scratch = (
            ()
            if splits is None
            else (
                torch.empty((rows, splits), dtype=torch.float32, device=logits.device),
                torch.empty((rows, splits), dtype=torch.int32, device=logits.device),
                torch.empty((rows,), dtype=torch.int32, device=logits.device),
            )
        )
        out = torch.empty((rows,), dtype=torch.int64, device=logits.device)
        launch = _argmax_launch(logits, out, rows, scratch, vocab_offset)
        launch.kernel.warmup(*launch.args, **launch.kwargs, grid=(1,))._init_handles()


def launch_gluon_vocab_parallel_argmax_keys_gfx950(
    logits: torch.Tensor,
    *,
    vocab_offset: int,
    out: torch.Tensor,
    warm_variants: bool,
) -> torch.Tensor:
    """Each row's vocab-parallel argmax key of a vocabulary shard, in one launch.

    The argmax of :func:`launch_gluon_argmax_gfx950` packed as
    ``vocab_parallel_argmax_keys`` packs it: int64 MAX over every shard's
    keys picks the largest value, then the lowest global index.

    Args:
        logits: Logits ``[M, N]`` of the shard: FP16, BF16 or FP32 rows with
            unit column stride and ``N >= 4096``.
        vocab_offset: Global index of column 0.
        out: Contiguous INT64 destination ``[M]`` on the logits' device.
        warm_variants: Also compile, without launching, the launch of every
            other row tier.

    Returns:
        ``out``.
    """
    if not _supports_gluon(logits):
        raise ValueError(
            "argmax keys take FP16/BF16/FP32 [M, N >= 4096] logits with unit "
            "column stride"
        )
    if out.shape != (logits.shape[0],) or out.dtype != torch.int64:
        raise ValueError("argmax keys must be int64 [M]")
    M, N = logits.shape
    if not 0 <= vocab_offset <= 0xFFFFFFFF - N:
        raise ValueError("global vocabulary indices must fit in 32 bits")
    if out.stride(0) != 1 or out.device != logits.device:
        raise ValueError("argmax keys must be contiguous on the logits' device")
    if M == 0:
        return out
    if warm_variants:
        _warm_vocab_parallel_argmax_keys_variants(logits, vocab_offset)
    splits = _split_count(M, N)
    scratch = () if splits is None else _get_atomic_scratch(M, splits, logits.device)
    launch = _argmax_launch(logits, out, M, scratch, vocab_offset)
    launch.kernel[launch.grid](*launch.args, **launch.kwargs)
    return out
