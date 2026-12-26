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

"""Quantized row-owned two-shot all-reduce fused with the residual add and
RMSNorm, for prefill-sized rows.

The exchange of ``LamportResidualRMSNorm`` (``residual_rmsnorm.py``) at
fabric-bound sizes: each rank owns a block of ``ceil(rows / world)`` rows,
receives its peers' partials of them, reduces, and sends the reduced rows to
every rank, which adds its residual and normalizes. Both transfers carry
quantized rows instead of BF16, so each moves about 1.1 bytes per element
instead of 2 (``int8`` and ``fp8``):

  encode: per ``group`` consecutive elements of a row, ``scale =
          max(|x|max, 1e-30) / Q`` (Q = 127 for int8, 448 for fp8 E4M3) and
          ``code = clamp(x * (1 / scale), -Q, Q)``, rounded to the nearest
          integer (int8, half to even) or E4M3 value (fp8); every step one
          correctly rounded FP32 operation, the scale stored as FP32.
  decode: ``code * scale`` in FP32.

An owner sums the decoded peer partials and its own exact BF16 partial in
FP32 rank order and encodes the sum once more for the gather. Every rank,
the owner included, decodes the same codes and rounds them to BF16: that is
the reduced row the residual add and RMSNorm see, so all ranks keep
bitwise-identical residual streams.

A rank's partial may also be the deferred finalize of its MoE routes
(``run_moe_combine``), computed where the kernel reads the partial: BF16
route rows times their FP32 weights summed with FMAs in top-k slot order in
FP32 and rounded to BF16, then the shared expert's row, if any, added in FP32
and rounded again. That is bitwise the finalize of a MoE kernel declaring
``deferred_finalize_is_slot_sum`` (``moe_finalize_add_shared``), so the
outputs are bitwise those of ``run`` on the finalized rows, without the
finalize launch and its write and re-read of the partial.

Unlike the Lamport mailboxes, code bytes have no free value for an empty
marker, so readiness travels through a flag per row and transfer: after a
row's stores complete, its sender writes the launch's epoch into the
receiver's flag, which the receiver polls before it reads the row. Programs
take rows from per-phase work counters rather than a fixed share, so the
fabric's uneven service of different CUs does not leave the slowest program's
rows for last, and a row moves on to the next phase as soon as it is ready.
Only the first programs of a launch to start push rows over the fabric
(``senders_for``); the others normalize the rows that have arrived
meanwhile. Fewer concurrent senders use the links better, and the local
normalization then runs under the transfers instead of after them.
"""

import torch
from tokenspeed_kernel._triton import gl, gluon, libdevice, triton
from tokenspeed_kernel.ops.communication._iris import IrisGroup, allocation_bytes
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_group_heap_base,
    iris_arch_policy,
)
from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
    _iris_fp8_group_quantize,
)
from tokenspeed_kernel.ops.communication.iris import check_fp8_group_outputs
from tokenspeed_kernel.platform import current_platform

# Largest code magnitude of each payload format.
QUANTIZED_ALL_REDUCE_FORMATS = {"int8": 127.0, "fp8": 448.0}
QUANTIZED_ALL_REDUCE_GROUP_SIZES = (32, 128)


class QuantizedResidualRMSNorm:
    """Own the mailboxes, flags and work counters of one group's quantized
    reduction.

    ``inbox[source][slot]`` receives peer ``source``'s encoded partial of
    this rank's owned row ``slot``; ``gather[owner][slot]`` receives the
    encoded sum of owner ``owner``'s row ``slot``. Both hold codes and FP32
    scales, and each row has a flag beside them that its sender sets to the
    launch's epoch once the row has landed. Slots, not rows, address them, so
    launches may use any row count up to the prepared capacity in any order,
    on every rank alike; the flags of one launch order every reuse in the
    next (see the kernel), so the state needs no barrier between launches.
    """

    NUM_WARPS = 4
    # One program per CU at most; programs loop over the work they take.
    MAX_PROGRAMS = 256
    # Per launch parity: the work counters of the three phases and the
    # count of programs that started (which makes the first ones senders).
    COUNTERS = 4

    @staticmethod
    def senders_for(
        programs: int, world_size: int, rows: int, moe_combine: bool
    ) -> int:
        """Programs of a launch of ``rows`` rows that push rows over the
        fabric (phases 1 and 2); the rest only normalize (phase 3).

        Every program sends while no program has more than one slot to
        send, where the split would only take parallelism away. Past that,
        plain partials measured best with half the programs sending. A MoE
        combine's senders also read ``top_k + 1`` route rows per partial
        row, so it takes three quarters.
        """
        if triton.cdiv(rows, world_size) <= programs:
            return programs
        if moe_combine:
            return max(1, programs * 3 // 4)
        return max(1, programs // 2)

    @staticmethod
    def chunk(width: int) -> int:
        """Columns one program step covers: the widest power of two of at
        most 2048 columns that divides ``width`` and gives every lane at
        least 4 elements, or 0 when none does."""
        lanes = 64 * QuantizedResidualRMSNorm.NUM_WARPS
        for chunk in (2048, 1024):
            if width % chunk == 0 and chunk >= 4 * lanes:
                return chunk
        return 0

    @staticmethod
    def supported(world_size: int, width: int, group_size: int) -> bool:
        """Whether the kernel serves rows of ``width`` BF16 columns.

        A lane's elements stay inside one quantization group, and the FP8
        norm-output epilogue needs whole 128-column groups per wave.
        """
        chunk = QuantizedResidualRMSNorm.chunk(width)
        lanes = 64 * QuantizedResidualRMSNorm.NUM_WARPS
        return (
            current_platform().is_cdna4
            and world_size in (4, 8)
            and group_size in QUANTIZED_ALL_REDUCE_GROUP_SIZES
            and chunk > 0
            and (chunk // lanes) <= group_size
            and width % 128 == 0
        )

    @staticmethod
    def heap_bytes(world_size: int, max_rows: int, width: int, group_size: int) -> int:
        """Symmetric heap bytes of a state, at the allocator's alignment."""
        slots = triton.cdiv(max_rows, world_size)
        mailbox = allocation_bytes(
            (world_size, slots, width), torch.uint8
        ) + allocation_bytes((world_size, slots, width // group_size), torch.float32)
        return (
            2 * mailbox
            + 2 * allocation_bytes((world_size, slots), torch.int64)
            + allocation_bytes((QuantizedResidualRMSNorm.MAX_PROGRAMS,), torch.int64)
            + allocation_bytes((2, QuantizedResidualRMSNorm.COUNTERS), torch.int32)
        )

    @staticmethod
    def programs_for(device: torch.device) -> int:
        """The launch's program count on ``device``: one per CU, at most
        ``MAX_PROGRAMS``."""
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        return min(QuantizedResidualRMSNorm.MAX_PROGRAMS, cus)

    def __init__(
        self,
        peers: IrisGroup,
        max_rows: int,
        width: int,
        quantization: str,
        group_size: int,
        programs: int,
    ):
        """Allocate the state on ``peers``' heap.

        Args:
            peers: The group's heap and ranks.
            max_rows: Most rows one launch reduces.
            width: BF16 row width.
            quantization: Payload format, a ``QUANTIZED_ALL_REDUCE_FORMATS``
                key.
            group_size: Elements per scale, in
                ``QUANTIZED_ALL_REDUCE_GROUP_SIZES``.
            programs: Programs per launch, at most ``MAX_PROGRAMS``
                (``programs_for``); any count is correct, every rank uses
                the same.
        """
        if (
            quantization not in QUANTIZED_ALL_REDUCE_FORMATS
            or not self.supported(peers.world_size, width, group_size)
            or not 1 <= programs <= self.MAX_PROGRAMS
            or max_rows < 1
        ):
            raise ValueError(
                f"unsupported quantized residual RMSNorm: world={peers.world_size}, "
                f"width={width}, quantization={quantization}, group={group_size}, "
                f"programs={programs}, max_rows={max_rows}"
            )
        world_size = peers.world_size
        self.peers = peers
        self.max_rows = max_rows
        self.width = width
        self.quantization = quantization
        self.group_size = group_size
        self.max_local_rows = triton.cdiv(max_rows, world_size)
        # Mailbox offsets are int32 within the prepared capacity.
        if world_size * self.max_local_rows * width >= 1 << 31:
            raise ValueError(f"{max_rows} rows of {width} exceed the int32 mailbox")
        groups = width // group_size
        shape = (world_size, self.max_local_rows)
        self.inbox_codes = peers.ctx.zeros(shape + (width,), dtype=torch.uint8)
        self.inbox_scales = peers.ctx.zeros(shape + (groups,), dtype=torch.float32)
        self.gather_codes = peers.ctx.zeros(shape + (width,), dtype=torch.uint8)
        self.gather_scales = peers.ctx.zeros(shape + (groups,), dtype=torch.float32)
        self.programs = programs
        # The rows' flags, beside their mailboxes; each program's launch
        # count (all equal: every program runs once per launch); and the
        # work and start counters of each launch parity. All live on the
        # heap, so the state holds no ordinary allocations. Flags and launch
        # counts are int64, so they never wrap (see ``_quantized_wait``).
        self.inbox_flags = peers.ctx.zeros(shape, dtype=torch.int64)
        self.gather_flags = peers.ctx.zeros(shape, dtype=torch.int64)
        self.epochs = peers.ctx.zeros((self.MAX_PROGRAMS,), dtype=torch.int64)
        self.tickets = peers.ctx.zeros((2, self.COUNTERS), dtype=torch.int32)
        self._policy = iris_arch_policy()

    def run(
        self,
        tensor: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        norm_out: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        fp8_out: torch.Tensor | None = None,
        fp8_scales_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(rmsnorm(sum + residual) * weight, sum + residual)``.

        ``sum`` is the BF16 rounding of the decoded group sum (see the
        module docstring); the residual add stays in FP32 for the norm and
        is rounded to BF16 when stored, as ``rmsnorm(x, weight, eps,
        residual=residual)`` computes it.

        Args:
            tensor: Contiguous BF16 ``[rows, width]`` partial, at most
                ``max_rows`` rows.
            residual: Contiguous BF16 ``[rows, width]`` residual, the same
                on every rank.
            weight: ``[width]`` RMSNorm weight.
            eps: RMSNorm epsilon, a model constant (it is compiled in).
            norm_out: Contiguous BF16 ``[rows, width]`` destination of the
                normalized rows; a new tensor when None.
            residual_out: Contiguous BF16 ``[rows, width]`` destination of
                the new residual; a new tensor when None.
            fp8_out: Contiguous FP8 E4M3 ``[rows, width]`` destination of the
                BF16 normalized rows quantized per column group, as
                ``LamportResidualRMSNorm.run`` writes it; None for no FP8
                output. Given exactly when ``fp8_scales_out`` is.
            fp8_scales_out: Contiguous scales: FP32 ``[rows, width // 128]``
                or UE8M0 uint8 ``[rows, width // 32]``.

        Returns:
            ``(norm_out, residual_out)``.
        """
        rows, width = tensor.shape
        assert tensor.dtype == torch.bfloat16 and tensor.is_contiguous()
        return self._launch(
            tensor,
            # Unread without the MoE combine.
            tensor,
            tensor,
            rows,
            residual,
            weight,
            eps,
            norm_out,
            residual_out,
            fp8_out,
            fp8_scales_out,
            moe_combine=False,
            top_k=1,
            has_shared=False,
        )

    def run_moe_combine(
        self,
        route_outputs: torch.Tensor,
        route_weights: torch.Tensor,
        shared_outputs: torch.Tensor | None,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        norm_out: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        fp8_out: torch.Tensor | None = None,
        fp8_scales_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``run`` on the MoE finalize of each rank's deferred routes.

        Each rank's partial is the finalize of its routes, computed where the
        kernel reads the partial (see the module docstring); the outputs are
        bitwise those of ``run`` on ``moe_finalize_add_shared`` of the
        routes, with one launch less.

        Args:
            route_outputs: BF16 ``[rows * top_k, width]`` contiguous route
                rows in token order (row ``row * top_k + slot``), every row
                defined (dropped routes hold zeros).
            route_weights: FP32 ``[rows, top_k]`` route weights, contiguous.
            shared_outputs: BF16 ``[rows, width]`` contiguous shared-expert
                rows, or None.
            residual, weight, eps, norm_out, residual_out, fp8_out,
            fp8_scales_out: As for ``run``.

        Returns:
            ``(norm_out, residual_out)``.
        """
        rows, top_k = route_weights.shape
        assert route_weights.dtype == torch.float32 and route_weights.is_contiguous()
        assert route_outputs.dtype == torch.bfloat16 and route_outputs.is_contiguous()
        assert route_outputs.shape == (rows * top_k, self.width)
        has_shared = shared_outputs is not None
        if has_shared:
            assert shared_outputs.shape == (rows, self.width)
            assert shared_outputs.dtype == torch.bfloat16
            assert shared_outputs.is_contiguous()
        return self._launch(
            route_outputs,
            route_weights,
            # Unread without a shared expert.
            shared_outputs if has_shared else route_outputs,
            rows,
            residual,
            weight,
            eps,
            norm_out,
            residual_out,
            fp8_out,
            fp8_scales_out,
            moe_combine=True,
            top_k=top_k,
            has_shared=has_shared,
        )

    def _launch(
        self,
        partial: torch.Tensor,
        route_weights: torch.Tensor,
        shared: torch.Tensor,
        rows: int,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        norm_out: torch.Tensor | None,
        residual_out: torch.Tensor | None,
        fp8_out: torch.Tensor | None,
        fp8_scales_out: torch.Tensor | None,
        *,
        moe_combine: bool,
        top_k: int,
        has_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        width = partial.shape[1]
        assert 0 < rows <= self.max_rows and width == self.width
        assert residual.dtype == torch.bfloat16 and residual.is_contiguous()
        assert residual.shape == (rows, width) and weight.shape == (width,)
        weight = weight.contiguous()
        if norm_out is None:
            norm_out = torch.empty_like(residual)
        if residual_out is None:
            residual_out = torch.empty_like(residual)
        for out in (norm_out, residual_out):
            assert out.shape == (rows, width) and out.dtype == torch.bfloat16
            assert out.is_contiguous()
        fp8 = check_fp8_group_outputs(rows, width, fp8_out, fp8_scales_out)
        chunk = self.chunk(width)
        iris_quantized_residual_rmsnorm[(self.programs,)](
            partial,
            route_weights,
            shared,
            residual,
            weight,
            norm_out,
            residual_out,
            self.inbox_codes,
            self.inbox_scales,
            self.gather_codes,
            self.gather_scales,
            self.inbox_flags,
            self.gather_flags,
            self.epochs,
            self.tickets,
            self.peers.addresses[: self.peers.world_size],
            rows,
            # Unwritten without the FP8 outputs.
            fp8_out if fp8 else norm_out,
            fp8_scales_out if fp8 else norm_out,
            self.senders_for(self.programs, self.peers.world_size, rows, moe_combine),
            RANK=self.peers.rank,
            WIDTH=width,
            GROUP=self.group_size,
            FORMAT=self.quantization,
            MAX_LOCAL_ROWS=self.max_local_rows,
            EPS=eps,
            CHUNK=chunk,
            NUM_WARPS=self.NUM_WARPS,
            FP8_OUT=fp8,
            MOE_COMBINE=moe_combine,
            TOP_K=top_k,
            HAS_SHARED=has_shared,
            PEER_STORE_CACHE=self._policy.peer_signal_store,
            WAIT_STORES=self._policy.wait_stores,
            num_warps=self.NUM_WARPS,
            # Every product and sum rounds on its own, as documented: no FMA
            # contraction of the decode into the owner's sum.
            enable_fp_fusion=False,
        )
        return norm_out, residual_out


def _quantized_residual_rmsnorm_metadata(grid, kernel, args):
    """Proton bytes and FLOPs of one launch.

    Local memory: the partial (or the route rows it finalizes) and the
    residual and weight reads, the two BF16 output writes (and the FP8 codes
    and scales when requested), the owner's inbox reads and the gather reads.
    Fabric: each rank sends the encoded ``(world - 1) / world`` of its
    partial to the owners and, as an owner, its encoded rows to the other
    ranks.
    """
    rows = args["rows"]
    width = args["WIDTH"]
    world = len(args["heaps"])
    elements = rows * width
    # A code byte per element and an FP32 scale per group.
    encoded = elements + 4 * elements // args["GROUP"]
    fabric = 2 * encoded * (world - 1) // world
    fp8_bytes = elements + elements // 32 if args["FP8_OUT"] else 0
    partial_rows = 1
    combine_flops = 0
    if args["MOE_COMBINE"]:
        partial_rows = args["TOP_K"] + int(args["HAS_SHARED"])
        combine_flops = 2 * elements * partial_rows
    return {
        "name": kernel.name,
        "bytes": 2 * ((3 + partial_rows) * elements + width)
        + 2 * encoded
        + fabric
        + fp8_bytes,
        "flops32": elements * (3 * world + 12) + combine_flops,
    }


@gluon.jit
def _quantized_encode(values, GROUP: gl.constexpr, FORMAT: gl.constexpr):
    """Encode FP32 ``values [groups, GROUP]`` per row of the tensor.

    Returns ``(codes, scales)``: uint8 code bytes in ``values``' layout and
    FP32 ``[groups]`` scales (the module docstring has the arithmetic).
    """
    if FORMAT == "int8":
        limit: gl.constexpr = 127.0
    else:
        limit: gl.constexpr = 448.0
    amax = gl.max(gl.abs(values), 1)
    scale = gl.div_rn(gl.maximum(amax, 1e-30), gl.full_like(amax, limit))
    inverse = gl.div_rn(gl.full_like(scale, 1.0), scale)
    scaled = values * gl.expand_dims(inverse, 1)
    scaled = gl.minimum(gl.maximum(scaled, -limit), limit)
    if FORMAT == "int8":
        codes = libdevice.rint(scaled).to(gl.int8).to(gl.uint8, bitcast=True)
    else:
        codes = scaled.to(gl.float8e4nv).to(gl.uint8, bitcast=True)
    return codes, scale


@gluon.jit
def _quantized_decode(encoded, FORMAT: gl.constexpr):
    """Decode ``(codes, scales)``: uint8 code bytes ``[groups, GROUP]`` and
    their FP32 ``[groups]`` scales, to FP32."""
    codes, scales = encoded
    if FORMAT == "int8":
        values = codes.to(gl.int8, bitcast=True).to(gl.float32)
    else:
        values = codes.to(gl.float8e4nv, bitcast=True).to(gl.float32)
    return values * gl.expand_dims(scales, 1)


@gluon.jit
def _iris_heap_pointer(heap, pointer, heaps, RANK: gl.constexpr):
    """``pointer`` into this rank's heap, moved to the heap based at
    ``heap``; heap allocations are 16-byte aligned."""
    offset = pointer.to(gl.uint64) - heaps[RANK]
    return gl.multiple_of((heap + offset).to(pointer.dtype), 16)


@gluon.jit
def _quantized_store(codes, scales, codes_ptr, scales_ptr, offsets, groups, CACHE):
    """Store one chunk's codes and scales at a mailbox's code and scale bases."""
    gl.amd.cdna4.buffer_store(codes, codes_ptr, offsets, cache=CACHE)
    gl.amd.cdna4.buffer_store(scales, scales_ptr, groups, cache=CACHE)


@gluon.jit
def _quantized_load(codes_ptr, scales_ptr, offsets, groups):
    """Load one chunk of a mailbox row as ``(codes, scales)``."""
    codes = gl.amd.cdna4.buffer_load(codes_ptr, offsets, cache=".cg")
    scales = gl.amd.cdna4.buffer_load(scales_ptr, groups, cache=".cg")
    return codes, scales


@gluon.jit
def _quantized_partial(
    input_ptr,
    route_weights_ptr,
    shared_ptr,
    row,
    offsets,
    WIDTH: gl.constexpr,
    MOE_COMBINE: gl.constexpr,
    TOP_K: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """The BF16 chunk of this rank's partial of ``row`` at column ``offsets``.

    Without ``MOE_COMBINE`` it is ``input_ptr[row]``. With it, the slot-sum
    finalize of the row's deferred routes ``input_ptr[row * TOP_K + slot]``
    (every row defined): BF16 route rows times their FP32 weights summed in
    top-k slot order with one FMA each, rounded to BF16; with ``HAS_SHARED``
    the shared expert's row ``shared_ptr[row]`` is added in FP32 and the sum
    rounded again (``moe_finalize_add_shared``'s arithmetic).
    """
    # Row bases advance in int64 (route rows reach rows * TOP_K * WIDTH);
    # column offsets stay int32.
    if MOE_COMBINE:
        total = gl.zeros(offsets.shape, gl.float32, offsets.type.layout)
        for slot in gl.static_range(TOP_K):
            weight = gl.load(route_weights_ptr + row.to(gl.int64) * TOP_K + slot)
            route = gl.amd.cdna4.buffer_load(
                input_ptr + (row.to(gl.int64) * TOP_K + slot) * WIDTH, offsets
            )
            total = gl.fma(route.to(gl.float32), weight, total)
        if HAS_SHARED:
            shared = gl.amd.cdna4.buffer_load(
                shared_ptr + row.to(gl.int64) * WIDTH, offsets
            )
            total = total.to(gl.bfloat16).to(gl.float32) + shared.to(gl.float32)
        return total.to(gl.bfloat16)
    else:
        return gl.amd.cdna4.buffer_load(input_ptr + row.to(gl.int64) * WIDTH, offsets)


@gluon.jit
def _quantized_ticket(tickets, parity, COUNTER: gl.constexpr):
    """Take the next slot of a phase's work (``COUNTER`` 0 to 2), or the
    next start order (3), in this launch."""
    return gl.atomic_add(tickets + parity * 4 + COUNTER, 1, sem="relaxed", scope="gpu")


@gluon.jit
def _quantized_wait(flags, indices, mask, epoch):
    """Wait until the local ``flags[indices]`` reach ``epoch`` where
    ``mask``, then acquire what their senders stored before them."""
    seen = gl.load(
        flags + indices, mask=mask, other=epoch, cache_modifier=".cv", volatile=True
    )
    # Flags and epochs are int64 and compare without wrapping: a slot that
    # launches of fewer rows never reach keeps an old flag for any number of
    # launches, which a modular 32-bit compare would take for a new one once
    # 2^31 launches behind.
    while gl.sum((mask & (seen - epoch < 0)).to(gl.int32), 0) != 0:
        seen = gl.load(
            flags + indices,
            mask=mask,
            other=epoch,
            cache_modifier=".cv",
            volatile=True,
        )
    gl.atomic_add(flags + indices, 0, mask=mask, sem="acquire", scope="sys")


@gluon.jit
def _quantized_publish(flags, heaps, ranks, index, epoch, mask, RANK: gl.constexpr):
    """Set flag ``index`` of ``flags`` in the heaps of ``ranks`` (where
    ``mask``) to ``epoch``, after every subgroup's row stores complete."""
    bases = _iris_group_heap_base(ranks, heaps)
    pointers = (bases + (flags.to(gl.uint64) - heaps[RANK])).to(flags.dtype) + index
    gl.store(pointers, epoch, mask=mask, cache_modifier=".wt")


@gluon.jit
def _quantized_send_partials(
    input_ptr,
    route_weights_ptr,
    shared_ptr,
    inbox_codes_ptr,
    inbox_scales_ptr,
    inbox_flags,
    heaps,
    rows,
    local_rows,
    slot,
    epoch,
    offsets,
    groups,
    ranks,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    GROUP: gl.constexpr,
    FORMAT: gl.constexpr,
    MAX_LOCAL_ROWS: gl.constexpr,
    CHUNK: gl.constexpr,
    MOE_COMBINE: gl.constexpr,
    TOP_K: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    PEER_STORE_CACHE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    """Phase 1 of a slot: push this rank's encoded partial of every peer's
    row ``slot`` to the peer's ``inbox[RANK][slot]``, then set its flag."""
    WORLD_SIZE: gl.constexpr = len(heaps)
    CHUNKS: gl.constexpr = WIDTH // CHUNK
    # Successive slots start at successive peers, so concurrent programs
    # spread their stores over every link.
    rotation = slot % (WORLD_SIZE - 1)
    partials = ()
    for step in gl.static_range(WORLD_SIZE - 1):
        peer = (RANK + 1 + (rotation + step) % (WORLD_SIZE - 1)) % WORLD_SIZE
        # A slot past the launch's rows loads a row in range, unsent.
        row = gl.minimum(peer * local_rows + slot, rows - 1)
        for chunk in gl.static_range(CHUNKS):
            partials += (
                _quantized_partial(
                    input_ptr,
                    route_weights_ptr,
                    shared_ptr,
                    row,
                    chunk * CHUNK + offsets,
                    WIDTH,
                    MOE_COMBINE,
                    TOP_K,
                    HAS_SHARED,
                ),
            )
    # Mailbox offsets stay within the int32 capacity (host check).
    mailbox_row = RANK * MAX_LOCAL_ROWS + slot
    for step in gl.static_range(WORLD_SIZE - 1):
        peer = (RANK + 1 + (rotation + step) % (WORLD_SIZE - 1)) % WORLD_SIZE
        if peer * local_rows + slot < rows:
            peer_heap = _iris_group_heap_base(peer, heaps)
            codes_ptr = _iris_heap_pointer(peer_heap, inbox_codes_ptr, heaps, RANK)
            scales_ptr = _iris_heap_pointer(peer_heap, inbox_scales_ptr, heaps, RANK)
            for chunk in gl.static_range(CHUNKS):
                codes, scales = _quantized_encode(
                    partials[step * CHUNKS + chunk].to(gl.float32), GROUP, FORMAT
                )
                _quantized_store(
                    codes,
                    scales,
                    codes_ptr,
                    scales_ptr,
                    mailbox_row * WIDTH + chunk * CHUNK + offsets,
                    mailbox_row * (WIDTH // GROUP) + chunk * (CHUNK // GROUP) + groups,
                    PEER_STORE_CACHE,
                )
    # Every subgroup drains its row stores before the flags go out.
    WAIT_STORES()
    gl.barrier()
    _quantized_publish(
        inbox_flags,
        heaps,
        ranks,
        mailbox_row,
        epoch,
        (ranks != RANK) & (ranks * local_rows + slot < rows),
        RANK,
    )


@gluon.jit
def _quantized_reduce_owned(
    input_ptr,
    route_weights_ptr,
    shared_ptr,
    inbox_codes_ptr,
    inbox_scales_ptr,
    gather_codes_ptr,
    gather_scales_ptr,
    inbox_flags,
    gather_flags,
    heaps,
    local_rows,
    slot,
    epoch,
    offsets,
    groups,
    ranks,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    GROUP: gl.constexpr,
    FORMAT: gl.constexpr,
    MAX_LOCAL_ROWS: gl.constexpr,
    CHUNK: gl.constexpr,
    MOE_COMBINE: gl.constexpr,
    TOP_K: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    PEER_STORE_CACHE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    """Phase 2 of an owned slot, once every peer's partial has landed: sum
    the decoded peer partials and this rank's BF16 partial in FP32 rank
    order, encode the sum and push it to ``gather[RANK][slot]`` of every
    rank, then set their flags."""
    WORLD_SIZE: gl.constexpr = len(heaps)
    CHUNKS: gl.constexpr = WIDTH // CHUNK
    # The own partial is local: read it while the peers' partials land.
    own = ()
    for chunk in gl.static_range(CHUNKS):
        own += (
            _quantized_partial(
                input_ptr,
                route_weights_ptr,
                shared_ptr,
                RANK * local_rows + slot,
                chunk * CHUNK + offsets,
                WIDTH,
                MOE_COMBINE,
                TOP_K,
                HAS_SHARED,
            ),
        )
    _quantized_wait(inbox_flags, ranks * MAX_LOCAL_ROWS + slot, ranks != RANK, epoch)
    terms = ()
    for peer in gl.static_range(WORLD_SIZE):
        for chunk in gl.static_range(CHUNKS):
            if peer == RANK:
                terms += (own[chunk],)
            else:
                terms += (
                    _quantized_load(
                        inbox_codes_ptr,
                        inbox_scales_ptr,
                        (peer * MAX_LOCAL_ROWS + slot) * WIDTH
                        + chunk * CHUNK
                        + offsets,
                        (peer * MAX_LOCAL_ROWS + slot) * (WIDTH // GROUP)
                        + chunk * (CHUNK // GROUP)
                        + groups,
                    ),
                )
    encoded = ()
    for chunk in gl.static_range(CHUNKS):
        for peer in gl.static_range(WORLD_SIZE):
            if peer == RANK:
                term = terms[peer * CHUNKS + chunk].to(gl.float32)
            else:
                term = _quantized_decode(terms[peer * CHUNKS + chunk], FORMAT)
            if peer == 0:
                total = term
            else:
                total += term
        encoded += (_quantized_encode(total, GROUP, FORMAT),)
    mailbox_row = RANK * MAX_LOCAL_ROWS + slot
    rotation = slot % WORLD_SIZE
    for step in gl.static_range(WORLD_SIZE):
        target_heap = _iris_group_heap_base((rotation + step) % WORLD_SIZE, heaps)
        codes_ptr = _iris_heap_pointer(target_heap, gather_codes_ptr, heaps, RANK)
        scales_ptr = _iris_heap_pointer(target_heap, gather_scales_ptr, heaps, RANK)
        for chunk in gl.static_range(CHUNKS):
            codes, scales = encoded[chunk]
            _quantized_store(
                codes,
                scales,
                codes_ptr,
                scales_ptr,
                mailbox_row * WIDTH + chunk * CHUNK + offsets,
                mailbox_row * (WIDTH // GROUP) + chunk * (CHUNK // GROUP) + groups,
                PEER_STORE_CACHE,
            )
    WAIT_STORES()
    gl.barrier()
    _quantized_publish(
        gather_flags, heaps, ranks, mailbox_row, epoch, ranks < WORLD_SIZE, RANK
    )


@gluon.jit
def _quantized_finish_rows(
    residual_ptr,
    norm_out_ptr,
    residual_out_ptr,
    fp8_out_ptr,
    fp8_scales_ptr,
    gather_codes_ptr,
    gather_scales_ptr,
    gather_flags,
    weights,
    rows,
    local_rows,
    slot,
    epoch,
    columns,
    offsets,
    groups,
    ranks,
    WORLD_SIZE: gl.constexpr,
    WIDTH: gl.constexpr,
    GROUP: gl.constexpr,
    FORMAT: gl.constexpr,
    MAX_LOCAL_ROWS: gl.constexpr,
    EPS: gl.constexpr,
    CHUNK: gl.constexpr,
    FP8_OUT: gl.constexpr,
):
    """Phase 3 of a slot, once every owner's reduced row has landed: for
    each owner's row ``slot``, decode it, round it to BF16, add the residual
    in FP32 and store ``residual_out``, then ``norm_out`` (and with
    ``FP8_OUT`` its E4M3 codes and FP32 or UE8M0 scales)."""
    CHUNKS: gl.constexpr = WIDTH // CHUNK
    FP8_GROUP: gl.constexpr = 32 if fp8_scales_ptr.dtype.element_ty == gl.uint8 else 128
    _quantized_wait(
        gather_flags,
        ranks * MAX_LOCAL_ROWS + slot,
        ranks * local_rows + slot < rows,
        epoch,
    )
    loaded = ()
    for owner in gl.static_range(WORLD_SIZE):
        # A slot past the launch's rows loads a row in range, unstored.
        base = gl.minimum(owner * local_rows + slot, rows - 1).to(gl.int64) * WIDTH
        for chunk in gl.static_range(CHUNKS):
            loaded += (
                (
                    _quantized_load(
                        gather_codes_ptr,
                        gather_scales_ptr,
                        (owner * MAX_LOCAL_ROWS + slot) * WIDTH
                        + chunk * CHUNK
                        + offsets,
                        (owner * MAX_LOCAL_ROWS + slot) * (WIDTH // GROUP)
                        + chunk * (CHUNK // GROUP)
                        + groups,
                    ),
                    gl.amd.cdna4.buffer_load(
                        residual_ptr + base, chunk * CHUNK + offsets
                    ),
                ),
            )
    for owner in gl.static_range(WORLD_SIZE):
        row = owner * local_rows + slot
        if row < rows:
            base = row.to(gl.int64) * WIDTH
            totals = ()
            squares = gl.zeros(groups.shape, gl.float32, groups.type.layout)
            for chunk in gl.static_range(CHUNKS):
                encoded, residual = loaded[owner * CHUNKS + chunk]
                reduced = _quantized_decode(encoded, FORMAT).to(gl.bfloat16)
                total = reduced.to(gl.float32) + residual.to(gl.float32)
                gl.amd.cdna4.buffer_store(
                    total.to(gl.bfloat16),
                    residual_out_ptr + base,
                    chunk * CHUNK + offsets,
                )
                squares += gl.sum(total * total, 1)
                totals += (total,)
            inverse_rms = gl.rsqrt(gl.sum(squares, 0) / WIDTH + EPS)
            for chunk in gl.static_range(CHUNKS):
                normed = (totals[chunk] * inverse_rms * weights[chunk]).to(gl.bfloat16)
                gl.amd.cdna4.buffer_store(
                    normed, norm_out_ptr + base, chunk * CHUNK + offsets
                )
                if FP8_OUT:
                    _iris_fp8_group_quantize(
                        gl.convert_layout(
                            gl.reshape(normed, [CHUNK]), columns.type.layout
                        ),
                        columns,
                        columns < CHUNK,
                        fp8_out_ptr + base + chunk * CHUNK,
                        fp8_scales_ptr
                        + row.to(gl.int64) * (WIDTH // FP8_GROUP)
                        + chunk * (CHUNK // FP8_GROUP),
                        0,
                        CHUNK,
                        CHUNK,
                    )


@gluon.jit(
    launch_metadata=_quantized_residual_rmsnorm_metadata,
    do_not_specialize=["rows", "senders"],
)
def iris_quantized_residual_rmsnorm(
    input_ptr,
    route_weights_ptr,
    shared_ptr,
    residual_ptr,
    weight_ptr,
    norm_out_ptr,
    residual_out_ptr,
    inbox_codes_ptr,
    inbox_scales_ptr,
    gather_codes_ptr,
    gather_scales_ptr,
    inbox_flags,
    gather_flags,
    epochs,
    tickets,
    heaps,
    rows,
    fp8_out_ptr,
    fp8_scales_ptr,
    senders,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    GROUP: gl.constexpr,
    FORMAT: gl.constexpr,
    MAX_LOCAL_ROWS: gl.constexpr,
    EPS: gl.constexpr,
    CHUNK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    FP8_OUT: gl.constexpr,
    MOE_COMBINE: gl.constexpr,
    TOP_K: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    PEER_STORE_CACHE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    """All-reduce BF16 rows as quantized payloads, then add the residual and
    RMSNorm (TP4/TP8).

    With ``MOE_COMBINE`` each rank's partial is the finalize of its MoE
    routes ``input_ptr`` (``TOP_K`` per row, weights ``route_weights_ptr``,
    with ``HAS_SHARED`` the shared expert's rows ``shared_ptr``), computed
    where phases 1 and 2 read the partial (``_quantized_partial``).

    Rank ``o`` owns rows ``[o * L, (o + 1) * L)`` of the launch's ``rows``,
    ``L = ceil(rows / world)``; slot ``s`` names row ``s`` of every owner.
    A slot goes through three phases, each a work item:

    1. ``_quantized_send_partials``: push this rank's encoded partials of
       slot ``s`` to its owners and set their inbox flags.
    2. ``_quantized_reduce_owned``: once the owned row's inbox flags are
       set, reduce, encode, push the sum to every rank and set their gather
       flags.
    3. ``_quantized_finish_rows``: once the slot's gather flags are set,
       residual add and RMSNorm of every owner's row of the slot.

    Each phase has its own work counter, and a program moves on to the next
    phase once the current one has no slot left to take. So a row moves on
    as soon as it is ready, and the fabric's uneven service of different CUs
    does not leave a slow program's fixed share for last. The first
    ``senders`` programs to start (by a start counter, not by program id)
    run phases 1 and 2, then phase 3; the others go straight to phase 3, which
    they run under the senders' transfers. Every row a program waits for has
    been taken by a running program that waits on nothing still untaken, the
    first sender having started before any program waits: progress needs no
    co-residency.

    Reuse needs no barrier between launches: a rank's read of a mailbox row
    always precedes a flag its writer waits for before the writer's launch
    ends or before it writes the row again. An owner sets a slot's gather
    flags only after reading the slot's inbox rows, and every rank's phase 3
    waits for those flags, so no rank pushes into an inbox row that its
    owner may still read. A rank sets its inbox flags of a launch only after
    its previous launch, phase 3 included, and an owner waits for every
    rank's inbox flag of a slot before pushing the slot's gather row, so no
    owner overwrites a gather row that a rank may still read. Flags hold the
    launch's epoch, the same in every program (``epochs[program]`` counts
    launches); work counters alternate by epoch parity, and program 0 clears
    the other parity's, unused until the next launch.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    gl.static_assert(WORLD_SIZE == 4 or WORLD_SIZE == 8)
    gl.static_assert(WIDTH % CHUNK == 0 and CHUNK % GROUP == 0)
    CHUNKS: gl.constexpr = WIDTH // CHUNK
    CHUNK_GROUPS: gl.constexpr = CHUNK // GROUP
    VEC: gl.constexpr = CHUNK // (64 * NUM_WARPS)
    layout: gl.constexpr = gl.BlockedLayout([VEC], [64], [NUM_WARPS], [0])
    rank_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    program = gl.program_id(0)
    epoch = gl.load(epochs + program) + 1
    parity = (epoch % 2).to(gl.int32)
    if program == 0:
        for counter in gl.static_range(4):
            gl.store(tickets + (1 - parity) * 4 + counter, 0)
    local_rows = (rows + WORLD_SIZE - 1) // WORLD_SIZE

    columns = gl.arange(0, CHUNK, layout=layout)
    offsets = gl.reshape(columns, [CHUNK_GROUPS, GROUP])
    groups = gl.arange(0, CHUNK_GROUPS, layout=gl.SliceLayout(1, offsets.type.layout))
    ranks = gl.arange(0, WORLD_SIZE, layout=rank_layout)
    weights = ()
    for chunk in gl.static_range(CHUNKS):
        weights += (
            gl.amd.cdna4.buffer_load(weight_ptr, chunk * CHUNK + offsets).to(
                gl.float32
            ),
        )

    # The first ``senders`` programs to start push over the fabric; the
    # start counter, one more contended atomic, only where some do not.
    sender = True
    if senders < gl.num_programs(0):
        sender = _quantized_ticket(tickets, parity, 3) < senders
    slot = local_rows
    if sender:
        slot = _quantized_ticket(tickets, parity, 0)
    while slot < local_rows:
        _quantized_send_partials(
            input_ptr,
            route_weights_ptr,
            shared_ptr,
            inbox_codes_ptr,
            inbox_scales_ptr,
            inbox_flags,
            heaps,
            rows,
            local_rows,
            slot,
            epoch,
            offsets,
            groups,
            ranks,
            RANK,
            WIDTH,
            GROUP,
            FORMAT,
            MAX_LOCAL_ROWS,
            CHUNK,
            MOE_COMBINE,
            TOP_K,
            HAS_SHARED,
            PEER_STORE_CACHE,
            WAIT_STORES,
        )
        slot = _quantized_ticket(tickets, parity, 0)
    # The last owner's block may be short.
    owned_rows = gl.minimum(gl.maximum(rows - RANK * local_rows, 0), local_rows)
    slot = owned_rows
    if sender:
        slot = _quantized_ticket(tickets, parity, 1)
    while slot < owned_rows:
        _quantized_reduce_owned(
            input_ptr,
            route_weights_ptr,
            shared_ptr,
            inbox_codes_ptr,
            inbox_scales_ptr,
            gather_codes_ptr,
            gather_scales_ptr,
            inbox_flags,
            gather_flags,
            heaps,
            local_rows,
            slot,
            epoch,
            offsets,
            groups,
            ranks,
            RANK,
            WIDTH,
            GROUP,
            FORMAT,
            MAX_LOCAL_ROWS,
            CHUNK,
            MOE_COMBINE,
            TOP_K,
            HAS_SHARED,
            PEER_STORE_CACHE,
            WAIT_STORES,
        )
        slot = _quantized_ticket(tickets, parity, 1)
    slot = _quantized_ticket(tickets, parity, 2)
    while slot < local_rows:
        _quantized_finish_rows(
            residual_ptr,
            norm_out_ptr,
            residual_out_ptr,
            fp8_out_ptr,
            fp8_scales_ptr,
            gather_codes_ptr,
            gather_scales_ptr,
            gather_flags,
            weights,
            rows,
            local_rows,
            slot,
            epoch,
            columns,
            offsets,
            groups,
            ranks,
            WORLD_SIZE,
            WIDTH,
            GROUP,
            FORMAT,
            MAX_LOCAL_ROWS,
            EPS,
            CHUNK,
            FP8_OUT,
        )
        slot = _quantized_ticket(tickets, parity, 2)
    gl.store(epochs + program, epoch)
