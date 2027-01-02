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

from __future__ import annotations

import ctypes
import math
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import pytest
import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    PlatformInfo,
    current_platform,
)
from tokenspeed_kernel.registry import KernelRegistry, register_kernel
from tokenspeed_kernel.signature import FormatSignature, format_signatures

SampleRegistration = tuple[dict, Callable]


def detected_platform() -> PlatformInfo | None:
    """Return the current platform, or ``None`` when none is usable.

    ``current_platform()`` raises when PyTorch sees no GPU or unsupported
    architecture that. Tests gate themselves at import time, so turn that into
    a value they can branch on instead of a collection error.
    """
    try:
        return current_platform()
    except RuntimeError:
        return None


def is_amd() -> bool:
    platform = detected_platform()
    return platform is not None and platform.is_amd


def is_nvidia() -> bool:
    platform = detected_platform()
    return platform is not None and platform.is_nvidia


def is_cdna4() -> bool:
    platform = detected_platform()
    return platform is not None and platform.is_cdna4


def is_cdna5() -> bool:
    platform = detected_platform()
    return platform is not None and platform.is_cdna5


def is_rdna4() -> bool:
    platform = detected_platform()
    return platform is not None and platform.is_rdna4


def kernel_supported(name: str) -> bool:
    """Whether the registered kernel ``name`` can run on the detected device."""
    platform = detected_platform()
    spec = KernelRegistry.get().get_by_name(name)
    return (
        platform is not None
        and spec is not None
        and spec.capability.satisfied_by(platform)
    )


def cuda_graph_edges(
    graph: torch.cuda.CUDAGraph,
) -> tuple[list[int], list[int], list[int]]:
    """Return each CUDA graph edge's source, target and dependency type.

    Source and target are raw node handles, convertible to ``CUgraphNode``.
    """

    class EdgeData(ctypes.Structure):
        _fields_ = [
            ("from_port", ctypes.c_ubyte),
            ("to_port", ctypes.c_ubyte),
            ("type", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte * 5),
        ]

    # cuda-python's returned edge structs can reference released array storage.
    # Keep the CUDA driver's output arrays alive until their values are copied.
    driver = ctypes.CDLL("libcuda.so.1")
    get_edges = driver.cuGraphGetEdges_v2
    get_edges.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(EdgeData),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    get_edges.restype = ctypes.c_int
    raw = ctypes.c_void_p(graph.raw_cuda_graph())
    count = ctypes.c_size_t()
    assert get_edges(raw, None, None, None, ctypes.byref(count)) == 0
    sources = (ctypes.c_void_p * count.value)()
    targets = (ctypes.c_void_p * count.value)()
    edges = (EdgeData * count.value)()
    assert get_edges(raw, sources, targets, edges, ctypes.byref(count)) == 0
    return (
        sources[: count.value],
        targets[: count.value],
        [int(edge.type) for edge in edges[: count.value]],
    )


@contextmanager
def assert_no_triton_compile(*kernels: Any) -> Iterator[None]:
    """Fail if a Triton kernel compiles a new specialization in the block.

    Watches the given kernels, or every Triton and Gluon kernel when none is
    given.

    Every ``tl.constexpr`` value is part of the compile-cache key, so a
    per-batch quantity passed as a constexpr recompiles the kernel on every new
    shape. Warm the kernels before entering, covering each integer
    specialization class Triton still keys on for runtime scalars (divisible by
    16 or not), then launch them with shapes that vary the way serving does. A
    serving-path kernel that opts out of those classes (``do_not_specialize``,
    ``do_not_specialize_on_alignment``) warms once and sweeps across them.
    """
    compiled: Counter[str] = Counter()
    JITFunction = triton.runtime.JITFunction
    do_compile = JITFunction._do_compile

    def record(kernel: Any, *args: Any, **kwargs: Any) -> Any:
        if not kernels or any(kernel is watched for watched in kernels):
            compiled[kernel.fn.__name__] += 1
        return do_compile(kernel, *args, **kwargs)

    with patch.object(JITFunction, "_do_compile", record):
        yield
    report = ", ".join(
        f"{name} compiled {count} new specialization(s)"
        for name, count in compiled.items()
    )
    assert not compiled, f"{report}; a per-batch value is likely passed as tl.constexpr"


@contextmanager
def recorded_triton_launches() -> Iterator[list[str]]:
    """Collect the name of every Triton or Gluon kernel launched in the block,
    in launch order.

    Triton calls its launch hook on the host as it enqueues each kernel, in
    the launching process, so the record is complete even while other test
    processes share the GPU. A profiler's device records are not: ROCm's can
    miss a window's kernels. Kernels replayed from a captured graph do not
    pass through the hook.
    """
    names: list[str] = []

    def record(metadata: Any) -> None:
        # The compiled kernel's name, as a profiler reports it. Evaluating the
        # metadata (``get()``) would also run the kernel's own launch_metadata,
        # which may rename the launch (e.g. append its shape).
        names.append(metadata.data["name"])

    hooks = triton.knobs.runtime.launch_enter_hook
    hooks.add(record)
    try:
        yield names
    finally:
        hooks.remove(record)


@contextmanager
def recorded_kernel_launches(*kernels: Any) -> Iterator[list[list[Any]]]:
    """Collect, per kernel, the compiled kernels it launches in the block, in
    launch order.

    Every launch passes Triton's launch hook, whether ``kernel[grid](...)``
    goes through ``JITFunction.run`` or a ``cached_launch`` hit that skips it,
    so this observes both alike; the hook names the loaded binary by its
    function handle. A compiled kernel records what the launch selected: its
    constexpr values (``launched_constexpr``) and launch options
    (``compiled.metadata``, such as ``num_stages`` or ``waves_per_eu``).
    """
    launches: list[list[Any]] = [[] for _ in kernels]

    def record(metadata: Any) -> None:
        function = metadata.data["function"]
        for kernel, launched in zip(kernels, launches, strict=True):
            for cache in kernel.device_caches.values():
                for compiled in cache[0].values():
                    if compiled.function == function:
                        launched.append(compiled)
                        return

    hooks = triton.knobs.runtime.launch_enter_hook
    hooks.add(record)
    try:
        yield launches
    finally:
        hooks.remove(record)


def launched_constexpr(kernel: Any, compiled: Any, name: str) -> Any:
    """The value of ``kernel``'s constexpr parameter ``name`` that the
    compiled kernel ``compiled`` was specialized for."""
    return compiled.src.constants[(kernel.arg_names.index(name),)]


def assert_warmup_covers(
    kernels: Iterable[Any],
    warm: Callable[[], Any],
    run: Callable[[Any], Any],
    sweep: Iterable[Any],
) -> None:
    """Fail if ``run`` compiles any of ``kernels`` for a ``sweep`` value after
    ``warm`` prepared them from empty JIT caches.

    Clearing first keeps binaries an earlier test compiled from standing in
    for the ones ``warm`` must prepare.
    """
    kernels = tuple(kernels)
    for kernel in kernels:
        kernel.device_caches.clear()
    warm()
    with assert_no_triton_compile(*kernels):
        for value in sweep:
            run(value)


@contextmanager
def assert_no_cute_compile() -> Iterator[None]:
    """Fail if any CuTe DSL kernel is traced or compiled in the block.

    ``cute.compile`` traces and compiles on every call, and calling a
    ``@cute.jit`` function directly traces it on every call, so launches must
    reuse the compiled functions their caller cached. Warm the caller's cache
    before entering, then launch with shapes that vary the way serving does; a
    trace means the cache keys on a per-batch value or the launch bypasses it.
    """
    from cutlass.base_dsl.dsl import BaseDSL

    with patch.object(
        BaseDSL, "generate_mlir", autospec=True, side_effect=BaseDSL.generate_mlir
    ) as traces:
        yield
    # generate_mlir(dsl, funcBody, ...): the traced @cute.jit function.
    kernels = sorted({call.args[1].__qualname__ for call in traces.call_args_list})
    assert not kernels, (
        f"traced CuTe DSL kernel(s) {', '.join(kernels)} {traces.call_count} "
        "time(s); a per-batch value likely keys the compile cache"
    )


@contextmanager
def file_rendezvous() -> Iterator[str]:
    """Yield an ``init_method`` for the process group of the ranks a test
    spawns: a file store in a new directory, removed when the block ends.

    Use it in place of a probed TCP port. A probed port is free only while
    the probe holds it: rank 0's store binds it later, and another process
    can take it in between. On a shared host, another test's probe can also
    return the same port. The ranks then fail in the rendezvous, before any
    kernel launch. A file in a new directory has no such race.
    """
    with tempfile.TemporaryDirectory(prefix="rendezvous-") as directory:
        yield f"file://{directory}/store"


def assert_kpool_selections_match(
    got: tuple[torch.Tensor, torch.Tensor],
    want: tuple[torch.Tensor, torch.Tensor],
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    index_table: torch.Tensor,
    kv_table: torch.Tensor,
    req_ids: list[int],
    causal_lens: list[int],
    softmax_scale: float,
    pool_size: int,
    index_page_size: int,
    kv_page_size: int,
    topk_pools: int,
) -> None:
    """Assert two KPool selections of the same rows agree, but for pools tied
    at a row's threshold.

    Both are ``(FlatKV slots, counts)``; a row's slots are compared as a set,
    as the radix selectors emit them in no fixed order. The scorers round a
    row's FP32 scores with its place in a tile, so pools whose scores tie the
    row's ``topk_pools``-th within rounding may swap: every pool in one
    selection but not the other must score within 1e-5 of that threshold in
    the reference (``kpool_scores``). ``keys`` are the dequantized index rows
    (``page * index_page_size + row``); ``req_ids`` and ``causal_lens`` give
    each row's request and visible tokens.
    """
    from tokenspeed_kernel.numerics.torch.attention.kpool import kpool_scores

    got_slots, got_lens = got
    want_slots, want_lens = want
    assert torch.equal(got_lens, want_lens)
    for row, count in enumerate(got_lens.tolist()):
        got_set = set(got_slots[row, :count].tolist())
        want_set = set(want_slots[row, :count].tolist())
        if got_set == want_set:
            continue
        request = req_ids[row]
        columns = {page: col for col, page in enumerate(kv_table[request].tolist())}

        def pool_of(slot: int) -> int:
            column = columns[slot // kv_page_size]
            return (column * kv_page_size + slot % kv_page_size) // pool_size

        swapped = {pool_of(slot) for slot in got_set ^ want_set}
        num_pools = causal_lens[row] // pool_size
        pools = torch.arange(num_pools, device=keys.device)
        pages = index_table[request, pools // index_page_size].to(torch.int64)
        scores = kpool_scores(
            q[row],
            keys[pages * index_page_size + pools % index_page_size],
            weights[row],
            softmax_scale,
            apply_relu=True,
        )
        threshold = float(scores.sort(descending=True).values[topk_pools - 1])
        for pool in swapped:
            assert abs(float(scores[pool]) - threshold) <= 1e-5 * abs(threshold), (
                f"row {row} swaps pool {pool} scoring {float(scores[pool])} "
                f"away from its threshold {threshold}"
            )


def dsa_tie_rule_topk(
    scores: torch.Tensor, lens: torch.Tensor, topk: int
) -> torch.Tensor:
    """The gfx950 DSA top-``topk`` of each row of FP32 ``scores``, ties included.

    Row ``r`` selects among ``scores[r, :lens[r]]`` by the 32-bit order keys
    of the scores, so ``-0.0`` ranks below ``+0.0``. When more keys equal the
    ``topk``-th key than places remain, the tied keys of offset ``p`` fill
    them in ascending ``(p % 1024, p)``. Returns int64 ``[rows, topk]`` offsets
    in ascending order, ``-1`` past ``min(lens[r], topk)``.
    """
    rows, cols = scores.shape
    assert cols < 1 << 30, "the tie ranks take 30 bits"
    offsets = torch.arange(cols, device=scores.device).expand(rows, cols)
    rank = (offsets % 1024) * math.ceil(cols / 1024) + offsets // 1024
    bits = scores.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    keys = torch.where(bits >= 1 << 31, bits ^ 0xFFFFFFFF, bits | 1 << 31)
    order = torch.where(
        offsets < lens[:, None], (keys << 30) + ((1 << 30) - 1 - rank), -1
    )
    picked = torch.sort(order, dim=1, descending=True).indices[:, :topk]
    picked = torch.cat((picked, picked.new_full((rows, topk - picked.shape[1]), 0)), 1)
    kept = torch.arange(topk, device=scores.device) < lens.clamp(max=topk)[:, None]
    ascending = torch.sort(torch.where(kept, picked, cols), dim=1).values
    return torch.where(kept, ascending, -1)


def move_pages_past_int32(
    caches: tuple[torch.Tensor, ...], page_table: torch.Tensor
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Copy paged caches to the far end of pools larger than 2**31 elements.

    Every cache is ``[pages, ...]`` with the same page count. Each returned
    pool places those pages after more than ``2**31`` elements of unwritten
    pages, sized by the smallest page so it holds for every cache, and the
    returned page table points at them, so every page base a kernel computes
    exceeds the int32 range while only the used pages are written.
    """
    pages = caches[0].shape[0]
    first = 2**31 // min(cache[0].numel() for cache in caches) + 1
    pools = []
    for cache in caches:
        pool = torch.empty(
            (first + pages, *cache.shape[1:]), dtype=cache.dtype, device=cache.device
        )
        pool[first:].copy_(cache)
        pools.append(pool)
    return tuple(pools), page_table + first


def compiled_kernels(kernel: Any) -> list[Any]:
    """Every binary this process has compiled for a Triton ``kernel``, from its JIT cache."""
    return [
        binary
        for cache in kernel.device_caches.values()
        for binary in cache[0].values()
    ]


def assert_fp8_same_or_adjacent_at_midpoint(
    x: torch.Tensor,
    actual: torch.Tensor,
    reference: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> None:
    """Bound FP8 changes from reciprocal normalization to rounding boundaries."""
    assert x.shape == actual.shape == reference.shape
    assert actual.dtype == reference.dtype == torch.float8_e4m3fn
    actual_bits = actual.view(torch.uint8)
    reference_bits = reference.view(torch.uint8)
    differs = actual_bits != reference_bits
    assert torch.equal(actual_bits >> 7, reference_bits >> 7)
    code_delta = (actual_bits & 0x7F).to(torch.int16) - (reference_bits & 0x7F).to(
        torch.int16
    )
    assert (code_delta.abs() <= 1).all()
    if differs.any():
        midpoint = (actual.float()[differs] + reference.float()[differs]) * 0.5
        expanded_scales = scales.repeat_interleave(group_size, dim=-1)
        quotient = x.float()[differs] / expanded_scales[differs]
        # Allow a few FP32 rounding steps, not an arbitrary neighboring code.
        tolerance = 8 * torch.finfo(torch.float32).eps * midpoint.abs().clamp_min(1)
        assert ((quotient - midpoint).abs() <= tolerance).all()


def polling_cycles(assembly: str) -> list[list[str]]:
    """Return each loop of ``assembly`` from its target label to its back branch."""
    lines = assembly.splitlines()
    labels = {
        match[1]: index
        for index, line in enumerate(lines)
        if (match := re.match(r"^(\.LBB\w+):", line))
    }
    cycles = []
    for index, line in enumerate(lines):
        match = re.search(r"\bs_(?:cbranch_\w+|branch)\s+(\.LBB\w+)", line)
        if match and labels[match[1]] < index:
            cycles.append(lines[labels[match[1]] : index + 1])
    return cycles


def votes_with_subgroup_mask(cycle: list[str]) -> bool:
    """Return whether a polling cycle exits on one v_cmp lane mask.

    A cross-lane reduction (DPP steps and a lane read) or a workgroup
    exchange (LDS and s_barrier) on every retry would delay noticing data.
    """
    text = "\n".join(cycle)
    return (
        len(re.findall(r"v_cmp_ne_u32_e64 (?:s\[\d+:\d+\]|vcc), 0, v\d+", text)) == 1
        and re.search(r"_dpp|v_readlane|v_readfirstlane|s_barrier|\bds_", text) is None
    )


_VECTOR_WRITE = re.compile(r"^\s*(?:buffer|global|flat|scratch)_(?:store|atomic)")
_VECTOR_LOAD = re.compile(r"^\s*(?:buffer|global|flat|scratch)_load")


def vmcnt_zero_before_barrier(
    assembly: str, kernel: str, target: str
) -> list[tuple[str, bool, bool]]:
    """Check that other subgroups' memory accesses finished before ``target``.

    On gfx9 ``s_barrier`` does not wait for any counter, and a one-thread
    release's ``buffer_wbl2`` and ``s_waitcnt vmcnt(0)`` cover only its own
    subgroup's stores. Walk every control-flow path of ``kernel`` (branches
    that skip a block for inactive lanes model the subgroups that do not run
    it; a call may access memory).

    Returns:
        One ``(line, waited, barrier)`` per line matching the ``target``
        regex, each flag true when it holds on all paths reaching the line:
        ``waited`` when every vector store and atomic is followed by
        ``s_waitcnt vmcnt(0)`` and then ``s_barrier``, as a payload release
        needs; ``barrier`` when an ``s_barrier`` follows every vector memory
        access, as a release reporting completed reads needs.
    """
    lines = assembly.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{kernel}:"))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith(".Lfunc_end"))
    labels = {
        match[1]: index
        for index in range(start, end)
        if (match := re.match(r"^(\.LBB\w+):", lines[index]))
    }
    # State per line: this subgroup may have stores not yet counted out of
    # vmcnt; it may have stores, or any access, issued since the last barrier;
    # some subgroup may have passed the last barrier with stores in vmcnt.
    seen: dict[int, tuple[bool, ...]] = {}
    work = [(start + 1, (False,) * 4)]
    while work:
        index, state = work.pop()
        while index < end:
            old = seen.get(index)
            new = state if old is None else tuple(a or b for a, b in zip(old, state))
            if new == old:
                break
            seen[index] = new
            pending, stored, accessed, unsafe = new
            line = lines[index].split(";")[0]
            if re.search(r"\bs_waitcnt\b.*\bvmcnt\(0\)", line):
                pending = False
            elif _VECTOR_WRITE.search(line) or "s_swappc" in line:
                pending = stored = accessed = True
            elif _VECTOR_LOAD.search(line):
                accessed = True
            elif re.search(r"\bs_barrier\b", line):
                unsafe, stored, accessed = pending, False, False
            state = (pending, stored, accessed, unsafe)
            if match := re.search(r"\bs_(cbranch_\w+|branch)\s+(\.LBB\w+)", line):
                work.append((labels[match[2]], state))
                if match[1] == "branch":
                    break
            if re.search(r"\bs_(endpgm|setpc_b64)\b", line):
                break
            index += 1
    return [
        (
            lines[index].strip(),
            not (seen[index][1] or seen[index][3]),
            not seen[index][2],
        )
        for index in sorted(seen)
        if re.search(target, lines[index].split(";")[0])
    ]


def int_specialization_class(value: int) -> str:
    """The class Triton specializes a runtime integer on."""
    return "one" if value == 1 else "div16" if value % 16 == 0 else "other"


def warm_specialization_classes(run, key, sweep, pool) -> None:
    """Run one pool value per specialization key the sweep will hit.

    ``key`` maps a value to everything that selects a binary (integer classes,
    power-of-two buckets, launch configs). Which keys a sweep reaches can
    depend on the device, e.g. split counts follow the SM count; warming from
    a pool keeps the guard meaningful everywhere. A key no pool value reaches
    is warmed with its sweep value.
    """
    needed = {key(value) for value in sweep}
    for value in [*(v for v in pool if v not in sweep), *sweep]:
        if key(value) in needed:
            needed.discard(key(value))
            run(value)


# Block maxima for MXFP4 scale tests, all exact in BF16. Most are below 4, where
# the scale exponent ``floor(log2(amax)) - 2`` is negative; 0.0 is an all-zero
# block.
_MXFP4_SCALE_LADDER = (
    2.0**-20,
    2.0**-3,
    0.5,
    0.75,
    1.0,
    3.0,
    3.5,
    4.0,
    100.0,
    2.0**10,
    0.0,
)


def mxfp4_scale_byte(amax: float) -> int:
    """E8M0 scale byte the MXFP4 quantizers store for a block maximum.

    The quantizers round ``amax`` up to the next power of two when its
    significand is at least 1.75, then store
    ``clamp(floor(log2(amax)) - 2, -127, 127) + 127``. An all-zero block has
    ``log2(0) = -inf``, which clamps to -127 and gives byte 0.
    """
    if amax == 0.0:
        return 0
    significand, exponent = math.frexp(amax)  # amax = significand * 2**exponent
    log2_amax = exponent - 1 + (1 if significand >= 0.875 else 0)
    return min(max(log2_amax - 2, -127), 127) + 127


def make_mxfp4_scale_ladder(
    rows: int, blocks: int, *, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build BF16 rows whose 32-value blocks have known maxima.

    Block ``(row, block)`` takes maximum ``ladder[(row + block) % len(ladder)]``,
    so every maximum appears in every row and block column once ``rows`` and
    ``blocks`` reach the ladder length together. The other values in a block
    are that maximum times 0, +-0.5 or 0.25.

    Returns:
        ``(x, scale)``: ``x`` is ``[rows, blocks * 32]`` BF16 on ``device``;
        ``scale`` is the expected ``[rows, blocks]`` uint8 scale bytes on the
        CPU, in row-major (linear) layout.
    """
    ladder = torch.tensor(_MXFP4_SCALE_LADDER, dtype=torch.float32)
    index = (torch.arange(rows)[:, None] + torch.arange(blocks)[None, :]) % len(ladder)
    pattern = torch.tensor([1.0, -1.0, 0.5, -0.5, 0.25, 0.0, 0.5, -0.25]).repeat(4)
    x = (ladder[index][:, :, None] * pattern).reshape(rows, blocks * 32)
    scale = torch.tensor(
        [mxfp4_scale_byte(amax) for amax in _MXFP4_SCALE_LADDER], dtype=torch.uint8
    )[index]
    return x.to(device=device, dtype=torch.bfloat16), scale


def make_mxfp4_moe_weights(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    generator: torch.Generator,
    *,
    device: str = "cuda",
    scale_range: tuple[int, int] = (120, 121),
) -> dict[str, torch.Tensor]:
    def scales(*shape: int) -> torch.Tensor:
        return torch.randint(
            *scale_range,
            shape,
            dtype=torch.uint8,
            device=device,
            generator=generator,
        )

    return {
        "w13_weight": torch.randint(
            0,
            256,
            (num_experts, 2 * intermediate_size, hidden_size // 2),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        ),
        "w13_scale": scales(num_experts, 2 * intermediate_size, hidden_size // 32),
        "w2_weight": torch.randint(
            0,
            256,
            (num_experts, hidden_size, intermediate_size // 2),
            dtype=torch.uint8,
            device=device,
            generator=generator,
        ),
        "w2_scale": scales(num_experts, hidden_size, intermediate_size // 32),
    }


def make_fp8_per_channel_gemm_operands(m: int, n: int, k: int, seed: int):
    """Per-token FP8 activations and per-channel FP8 weights for ``A @ B.T``.

    Returns ``(a, a_scales, b, b_scales)``: ``a`` is ``[m, k]`` E4M3 with FP32
    ``[m, 1]`` scales and ``b`` is ``[n, k]`` E4M3 with FP32 ``[n, 1]`` scales.
    The weights are scaled so outputs have roughly unit variance.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=generator)
    b = torch.randn(n, k, device="cuda", generator=generator) / k**0.5
    b_scales = b.abs().amax(dim=1, keepdim=True) / 448.0
    b_fp8 = (b / b_scales).to(torch.float8_e4m3fn)
    a_fp8, a_scales = quantize_fp8(a, granularity="token")
    return a_fp8, a_scales, b_fp8, b_scales


def make_round_robin_topk(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    *,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = (
        torch.arange(num_tokens, device=device)[:, None]
        + torch.arange(top_k, device=device)
    ) % num_experts
    weights = torch.arange(1, top_k + 1, device=device, dtype=torch.float32)
    return (
        (weights / weights.sum()).expand(num_tokens, -1).contiguous(),
        ids.to(torch.int32),
    )


def dummy_impl(name: str) -> Callable:
    def impl(*args, **kwargs):
        return name

    impl.__name__ = name
    return impl


def _sample_registration(
    name: str,
    family: str,
    mode: str,
    solution: str,
    signatures: frozenset[FormatSignature],
    *,
    features: frozenset[str] | None = None,
    capability: CapabilityRequirement | None = None,
    priority: int = 10,
) -> SampleRegistration:
    return (
        {
            "family": family,
            "mode": mode,
            "name": name,
            "solution": solution,
            "features": features,
            "capability": capability,
            "signatures": signatures,
            "priority": priority,
        },
        dummy_impl(name),
    )


def make_sample_specs() -> dict[str, SampleRegistration]:
    return {
        "flashinfer_decode": _sample_registration(
            "flashinfer_decode",
            "attention",
            "decode",
            "flashinfer",
            format_signatures(
                ("q", "k_cache", "v_cache"), "dense", {torch.float16, torch.bfloat16}
            ),
            features=frozenset({"paged"}),
            capability=CapabilityRequirement(
                vendors=frozenset({"nvidia"}),
                min_arch_version=ArchVersion(8, 0),
            ),
            priority=18,
        ),
        "triton_decode": _sample_registration(
            "triton_decode",
            "attention",
            "decode",
            "triton",
            format_signatures(
                ("q", "k_cache", "v_cache"), "dense", {torch.float16, torch.bfloat16}
            ),
            features=frozenset({"paged"}),
            priority=10,
        ),
        "cutlass_prefill": _sample_registration(
            "cutlass_prefill",
            "attention",
            "prefill",
            "cutlass",
            format_signatures(
                ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
            ),
            capability=CapabilityRequirement(
                vendors=frozenset({"nvidia"}),
                min_arch_version=ArchVersion(9, 0),
            ),
            priority=16,
        ),
        "torch_decode": _sample_registration(
            "torch_decode",
            "attention",
            "decode",
            "torch",
            format_signatures(
                ("q", "k_cache", "v_cache"),
                "dense",
                {torch.float16, torch.bfloat16, torch.float32},
            ),
            features=frozenset({"paged"}),
            capability=CapabilityRequirement(),
            priority=10,
        ),
        "aiter_decode": _sample_registration(
            "aiter_decode",
            "attention",
            "decode",
            "aiter",
            format_signatures(
                ("q", "k_cache", "v_cache"), "dense", {torch.float16, torch.bfloat16}
            ),
            features=frozenset({"paged"}),
            capability=CapabilityRequirement(vendors=frozenset({"amd"})),
            priority=16,
        ),
        "cutlass_gemm": _sample_registration(
            "cutlass_gemm",
            "gemm",
            "mm",
            "cutlass",
            format_signatures(("a", "b"), "dense", {torch.float16, torch.bfloat16}),
            capability=CapabilityRequirement(
                vendors=frozenset({"nvidia"}),
                min_arch_version=ArchVersion(8, 0),
            ),
            priority=15,
        ),
        "triton_gemm": _sample_registration(
            "triton_gemm",
            "gemm",
            "mm",
            "triton",
            format_signatures(("a", "b"), "dense", {torch.float16, torch.bfloat16}),
            priority=10,
        ),
        "cutlass_grouped_gemm": _sample_registration(
            "cutlass_grouped_gemm",
            "gemm",
            "grouped_mm",
            "cutlass",
            format_signatures(("a", "b"), "dense", {torch.float16, torch.bfloat16}),
            capability=CapabilityRequirement(
                vendors=frozenset({"nvidia"}),
                min_arch_version=ArchVersion(9, 0),
            ),
            priority=16,
        ),
        "triton_grouped_gemm": _sample_registration(
            "triton_grouped_gemm",
            "gemm",
            "grouped_mm",
            "triton",
            format_signatures(("a", "b"), "dense", {torch.float16, torch.bfloat16}),
            priority=10,
        ),
        "triton_fused_moe": _sample_registration(
            "triton_fused_moe",
            "moe",
            "fused",
            "triton",
            format_signatures(
                ("x", "weight"), "dense", {torch.float16, torch.bfloat16}
            ),
            priority=12,
        ),
        "cutlass_fused_moe": _sample_registration(
            "cutlass_fused_moe",
            "moe",
            "fused",
            "cutlass",
            format_signatures(
                ("x", "weight"), "dense", {torch.float16, torch.bfloat16}
            ),
            capability=CapabilityRequirement(
                vendors=frozenset({"nvidia"}),
                min_arch_version=ArchVersion(9, 0),
            ),
            priority=15,
        ),
        "triton_modular_moe": _sample_registration(
            "triton_modular_moe",
            "moe",
            "modular",
            "triton",
            format_signatures("x", "dense", {torch.float16, torch.bfloat16}),
            priority=10,
        ),
        "cutlass_modular_moe": _sample_registration(
            "cutlass_modular_moe",
            "moe",
            "modular",
            "cutlass",
            format_signatures("x", "dense", {torch.float16, torch.bfloat16}),
            capability=CapabilityRequirement(
                vendors=frozenset({"nvidia"}),
                min_arch_version=ArchVersion(8, 0),
            ),
            priority=14,
        ),
    }


def register_all_samples(
    registry: KernelRegistry, samples: dict[str, SampleRegistration]
) -> None:
    if registry is not KernelRegistry.get():
        raise ValueError("sample registrations must target the active KernelRegistry")
    for options, impl in samples.values():
        register_kernel(**options)(impl)


class FakeTimer:
    """Benchmark timer that invokes the operation once and reports fixed samples."""

    def __init__(self) -> None:
        self.calls = 0
        self.cold_cache: list[bool] = []
        self.measurement_blocks: list[int] = []

    def measure(self, prepared, *, cold_cache: bool, measurement_blocks: int):
        # Imported lazily: conftest imports this module for every test.
        from tokenspeed_kernel.benchmark.graph import GraphMeasurement

        self.calls += 1
        self.cold_cache.append(cold_cache)
        self.measurement_blocks.append(measurement_blocks)
        prepared.invoke()
        return GraphMeasurement(
            samples_us=(2.0, 3.0, 4.0),
            median_us=3.0,
            p90_us=3.8,
            min_us=2.0,
            max_us=4.0,
            relative_mad=1.0 / 3.0,
            eager_warmup_iterations=5,
            replay_warmup_iterations=3,
            warmup_time_ms=1.0,
            capture_time_ms=2.0,
            first_replay_time_ms=3.0,
            measurement_time_ms=4.0,
        )


# A KV arena small enough for startup's probe and one past 2 GiB, for the tests
# that one compiled binary serves both (Triton keys a binary on whether a
# tensor's storage fits in 2 GB on AMD).
ARENA_TOKENS, ARENA_HQ, ARENA_HKV, ARENA_DIM = 24, 8, 2, 128
# Rows of the small arena; the large one holds more than 2 GiB of BF16 rows.
ARENA_SMALL_SLOTS = 64
ARENA_LARGE_SLOTS = 2**31 // (ARENA_HKV * ARENA_DIM * 2) + ARENA_SMALL_SLOTS
# Only AMD keys a binary on the 2 GiB bound; elsewhere both arenas share one
# binary anyway, so the > 4 GiB of caches these tests allocate would check
# nothing.
needs_amd_arena_key = pytest.mark.skipif(
    not is_amd(), reason="only AMD keys a binary on a tensor's 2 GiB bound"
)


def skip_without_arena_memory() -> None:
    """Skip a test whose two past-2-GiB caches do not fit in free memory."""
    needed = 2 * ARENA_LARGE_SLOTS * ARENA_HKV * ARENA_DIM * 2 + 2**30
    if torch.cuda.mem_get_info()[0] < needed:
        pytest.skip(f"the past-2-GiB arena needs {needed / 2**30:.1f} GiB free")


def arena_caches(slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 K / V caches of ``slots`` rows, the small or the past-2-GiB arena."""
    shape = (slots, ARENA_HKV, ARENA_DIM)
    return (
        torch.empty(shape, dtype=torch.bfloat16, device="cuda"),
        torch.empty(shape, dtype=torch.bfloat16, device="cuda"),
    )


def arena_slots(first: int) -> torch.Tensor:
    """ARENA_TOKENS distinct slots from ``first``, the same for every caller."""
    g = torch.Generator(device="cuda").manual_seed(7)
    return (
        first
        + torch.randperm(ARENA_SMALL_SLOTS, device="cuda", generator=g)[:ARENA_TOKENS]
    )


def mix_kernels(capture) -> list[str]:
    """Kernel names of the hyper-connection mix selections in a ShapeCapture.

    The GEMMs inside a Triton mix record their own selections after the mix
    does, so the last record is not necessarily the mix.
    """
    return [
        record.kernel_name
        for record in capture._records
        if (record.family, record.mode) == ("residual", "hyperconnection_mix")
    ]


def last_mix_kernel(capture) -> str:
    """The latest hyper-connection mix selection in a ShapeCapture."""
    return mix_kernels(capture)[-1]
