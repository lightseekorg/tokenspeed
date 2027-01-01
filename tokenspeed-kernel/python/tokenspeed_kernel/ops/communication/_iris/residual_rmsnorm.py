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

"""Row-owned Lamport all-reduce fused with the residual add and RMSNorm."""

import torch
from tokenspeed_kernel._triton import cached_launch, gl, gluon, triton
from tokenspeed_kernel.ops.communication._iris import IrisGroup
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_group_heap_base,
    _iris_sanitize_lamport_bf16x2,
    _iris_subgroup_any,
    iris_arch_policy,
)
from tokenspeed_kernel.ops.communication.iris import check_fp8_group_outputs
from tokenspeed_kernel.platform import current_platform


class LamportResidualRMSNorm:
    """Own the scatter and gather mailboxes of one group's fused reduction.

    A launch gives each rank a block of ``ceil(rows / world)`` rows. Every rank
    pushes its BF16 partial of a row to the row's owner; the owner sums the
    partials in FP32 rank order, rounds once to BF16 and pushes the reduced
    row to every rank, which adds its residual and normalizes. Mailbox words
    hold BF16 pairs and an empty marker. A consumer restores the markers of
    what it read: an owner before it publishes the reduced row, which is what
    lets a peer reuse its scatter slot in the next launch; a rank's gather
    slots before its launch ends, which precedes the next launch's scatter.
    So the mailboxes need no stage counters, and launches may use any row
    count up to the prepared capacity, in any order, on every rank alike.
    """

    # Column chunks per row, each pushed by one workgroup; one more
    # workgroup per row waits for the reduced row and normalizes it.
    CHUNKS = 8
    NUM_WARPS = 16
    # Owners' chunk workgroups spin until every peer's partial lands, so a
    # launch relies on all of them being resident at once: at 128 rows that
    # is up to 32 owned rows x 8 chunks per rank (TP4), about one 16-wave
    # workgroup per CU on gfx950.
    MAX_ROWS = 128

    @staticmethod
    def supported(world_size: int, width: int) -> bool:
        """Whether the kernel's layouts cover a row of ``width`` BF16 columns.

        A row is split into whole BF16 pairs per chunk, one 32-bit word per
        lane at most; the normalizing workgroup pads the row to a power of
        two that holds whole pairs in every lane.
        """
        threads = 64 * LamportResidualRMSNorm.NUM_WARPS
        chunks = LamportResidualRMSNorm.CHUNKS
        return (
            current_platform().is_cdna4
            and world_size in (4, 8)
            and width % (2 * chunks) == 0
            and 2 * threads <= width <= 2 * threads * chunks
        )

    def __init__(self, peers: IrisGroup, max_rows: int, width: int):
        if not self.supported(peers.world_size, width) or not (
            1 <= max_rows <= self.MAX_ROWS
        ):
            raise ValueError(
                f"unsupported fused residual RMSNorm: world={peers.world_size}, "
                f"width={width}, max_rows={max_rows}"
            )
        self.peers = peers
        self.max_rows = max_rows
        self.width = width
        self.max_local_rows = triton.cdiv(max_rows, peers.world_size)
        # scatter[source rank][owned row slot] receives each peer's partial.
        self.scatter = peers.ctx.empty(
            (peers.world_size, self.max_local_rows, width), dtype=torch.bfloat16
        )
        # gather[row] receives the row's reduced BF16 values from its owner.
        self.gather = peers.ctx.empty((max_rows, width), dtype=torch.bfloat16)
        for mailbox in (self.scatter, self.gather):
            # An empty word's high half is negative zero, which no payload sends.
            mailbox.view(torch.int32).fill_(-(1 << 31))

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

        ``sum`` is the BF16-rounded group sum of ``tensor``; the residual add
        stays in FP32 for the norm and is rounded to BF16 when stored, as
        ``rmsnorm(x, weight, eps, residual=residual)`` computes it.

        Args:
            tensor: BF16 ``[rows, width]`` partial, at most ``max_rows`` rows.
            residual: BF16 ``[rows, width]`` residual, the same on every rank.
            weight: ``[width]`` RMSNorm weight.
            eps: RMSNorm epsilon, a model constant (it is compiled in).
            norm_out: Contiguous BF16 ``[rows, width]`` destination of the
                normalized rows, such as a row window of a larger output; a
                new tensor when None.
            residual_out: Contiguous BF16 ``[rows, width]`` destination of
                the new residual; a new tensor when None.
            fp8_out: Contiguous FP8 E4M3 ``[rows, width]`` destination of
                the BF16 normalized rows quantized per column group, as the
                token-group quantizer would (``fp8_group_quantize_into``), in
                the same launch; None for
                no FP8 output. Given exactly when ``fp8_scales_out`` is.
            fp8_scales_out: Contiguous destination of the groups' scales:
                FP32 ``[rows, width // 128]`` or UE8M0 uint8
                ``[rows, width // 32]``.

        Returns:
            ``(norm_out, residual_out)``.
        """
        rows, width = tensor.shape
        assert tensor.dtype == torch.bfloat16
        # Local layout fix-ups only: every rank still runs the same launch.
        if not tensor.is_contiguous() or tensor.data_ptr() % 4:
            tensor = tensor.clone(memory_format=torch.contiguous_format)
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

        Each rank's partial is the finalize of its routes, computed by the
        chunk workgroups as they read them: BF16 route rows times their FP32
        weights summed with FMAs in top-k slot order in FP32 and rounded to
        BF16, then the shared expert's row, if any, added in FP32 and rounded
        again. It is bitwise the finalize of a MoE kernel declaring
        ``deferred_finalize_is_slot_sum`` (and of ``moe_finalize_add_shared``),
        so the outputs are bitwise those of ``run`` on it, with one launch
        less.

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
        assert route_weights.dtype == torch.float32
        assert route_outputs.dtype == torch.bfloat16
        assert route_outputs.shape[0] == rows * top_k
        has_shared = shared_outputs is not None
        if has_shared:
            assert shared_outputs.shape == (rows, route_outputs.shape[1])
            assert shared_outputs.dtype == torch.bfloat16
        for tensor in (route_outputs, route_weights) + (
            (shared_outputs,) if has_shared else ()
        ):
            assert tensor.is_contiguous()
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
        assert residual.shape == (rows, width) and weight.shape == (width,)
        assert residual.dtype == torch.bfloat16
        residual = residual.contiguous()
        weight = weight.contiguous()
        if norm_out is None:
            norm_out = torch.empty_like(residual)
        if residual_out is None:
            residual_out = torch.empty_like(residual)
        for out in (norm_out, residual_out):
            assert out.shape == (rows, width) and out.dtype == torch.bfloat16
            assert out.is_contiguous()
        fp8 = check_fp8_group_outputs(rows, width, fp8_out, fp8_scales_out)
        world_size = self.peers.world_size
        policy = iris_arch_policy()
        iris_lamport_residual_rmsnorm[(rows, self.CHUNKS + 1)](
            partial,
            residual,
            weight,
            norm_out,
            residual_out,
            self.scatter,
            self.gather,
            self.peers.addresses[:world_size],
            rows,
            route_weights,
            shared,
            # Unwritten without the FP8 outputs.
            fp8_out if fp8 else norm_out,
            fp8_scales_out if fp8 else norm_out,
            RANK=self.peers.rank,
            WIDTH=width,
            MAX_LOCAL_ROWS=self.max_local_rows,
            EPS=eps,
            CHUNKS=self.CHUNKS,
            ELEMENTS_PER_THREAD=triton.next_power_of_2(
                triton.cdiv(width, 64 * self.NUM_WARPS)
            ),
            NUM_WARPS=self.NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE=policy.peer_signal_store,
            WAIT_STORES=policy.wait_stores,
            MOE_COMBINE=moe_combine,
            TOP_K=top_k,
            HAS_SHARED=has_shared,
            FP8_OUT=fp8,
            num_warps=self.NUM_WARPS,
        )
        return norm_out, residual_out


def _residual_rmsnorm_metadata(grid, kernel, args):
    """Proton bytes and FLOPs of one launch.

    Local memory: the partial (or the route outputs it finalizes), residual
    and weight reads and the two output writes, plus the FP8 codes and
    scales when requested. Fabric: each rank sends ``(world - 1) / world`` of
    its partial to the owners and, as an owner, its reduced rows to the
    other ranks.
    """
    rows = args["rows"]
    width = args["WIDTH"]
    world = len(args["heaps"])
    elements = rows * width
    fabric = 2 * elements * (world - 1) // world
    routes = 1
    combine_flops = 0
    if args["MOE_COMBINE"]:
        routes = args["TOP_K"] + int(args["HAS_SHARED"])
        combine_flops = 2 * elements * routes
    fp8_bytes = 0
    fp8_flops = 0
    if args["FP8_OUT"]:
        # One code byte per element and an FP32 scale per 128 elements or a
        # UE8M0 byte per 32; the group max, the scaling and the clamp.
        fp8_bytes = elements + elements // 32
        fp8_flops = 3 * elements
    return {
        "name": kernel.name,
        "bytes": ((3 + routes) * elements + width + fabric) * 2 + fp8_bytes,
        "flops32": elements * (world + 5) + combine_flops + fp8_flops,
    }


@gluon.jit
def _iris_pack_bf16x2(even, odd):
    """Round FP32 pairs to BF16 and pack each pair into one 32-bit word."""
    low = even.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32)
    high = odd.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32)
    return low | (high << 16)


@gluon.jit
def _iris_moe_combine_pairs(
    route_ptr,
    route_weights_ptr,
    shared_ptr,
    row,
    pair,
    valid,
    PAIRS: gl.constexpr,
    TOP_K: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """One row's MoE finalize over BF16 column pairs, packed as BF16x2 words.

    The slot-sum finalize of a MoE kernel's deferred routes
    (``deferred_finalize_is_slot_sum``, e.g. the gfx950 A4W4 combine): BF16
    route rows ``route_ptr[row * TOP_K + slot]`` (every row defined) times
    their FP32 weights summed in top-k slot order in FP32, rounded to BF16;
    with ``HAS_SHARED`` the shared expert's BF16 row ``shared_ptr[row]`` is
    added in FP32 and the sum rounded again.
    """
    # A launch covers at most MAX_ROWS (128) rows, so route offsets fit int32.
    words = route_ptr.to(gl.pointer_type(gl.uint32), bitcast=True)
    acc_even = gl.zeros(pair.shape, gl.float32, pair.type.layout)
    acc_odd = gl.zeros(pair.shape, gl.float32, pair.type.layout)
    for slot in gl.static_range(TOP_K):
        weight = gl.load(route_weights_ptr + row * TOP_K + slot)
        word = gl.amd.cdna4.buffer_load(
            words, (row * TOP_K + slot) * PAIRS + pair, mask=valid, other=0
        )
        # Explicit FMAs, the finalize's arithmetic.
        acc_even = gl.fma((word << 16).to(gl.float32, bitcast=True), weight, acc_even)
        acc_odd = gl.fma(
            (word & 0xFFFF0000).to(gl.float32, bitcast=True), weight, acc_odd
        )
    if HAS_SHARED:
        shared = gl.amd.cdna4.buffer_load(
            shared_ptr.to(gl.pointer_type(gl.uint32), bitcast=True),
            row * PAIRS + pair,
            mask=valid,
            other=0,
        )
        acc_even = acc_even.to(gl.bfloat16).to(gl.float32) + (shared << 16).to(
            gl.float32, bitcast=True
        )
        acc_odd = acc_odd.to(gl.bfloat16).to(gl.float32) + (shared & 0xFFFF0000).to(
            gl.float32, bitcast=True
        )
    return _iris_pack_bf16x2(acc_even, acc_odd)


@gluon.jit
def _iris_residual_rmsnorm_chunk(
    input_ptr,
    route_weights_ptr,
    shared_ptr,
    scatter_ptr,
    gather_ptr,
    heaps,
    row,
    chunk,
    rows,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    MAX_LOCAL_ROWS: gl.constexpr,
    CHUNKS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
    MOE_COMBINE: gl.constexpr,
    TOP_K: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Send one column chunk of a row to its owner, or reduce it as the owner.

    The owner waits for every peer's chunk, sums in FP32 rank order, rounds
    once to BF16, restores its scatter slot's markers and only then pushes the
    reduced chunk to every rank's gather mailbox, itself included. With
    ``MOE_COMBINE`` the rank's partial is the MoE finalize of its routes
    (``_iris_moe_combine_pairs``), computed here instead of read.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    PAIRS: gl.constexpr = WIDTH // 2
    CHUNK: gl.constexpr = PAIRS // CHUNKS
    THREADS: gl.constexpr = 64 * NUM_WARPS
    PEER_STRIDE: gl.constexpr = MAX_LOCAL_ROWS * PAIRS
    # One word per lane; chunks smaller than the workgroup leave lanes idle.
    gl.static_assert(CHUNK <= THREADS and CHUNK * CHUNKS == PAIRS)
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    index = gl.arange(0, THREADS, layout=layout)
    valid = index < CHUNK
    pair = chunk * CHUNK + index
    local_rows = (rows + WORLD_SIZE - 1) // WORLD_SIZE
    owner = row // local_rows
    slot = row - owner * local_rows
    words = gl.pointer_type(gl.uint32)
    if MOE_COMBINE:
        local = _iris_moe_combine_pairs(
            input_ptr,
            route_weights_ptr,
            shared_ptr,
            row,
            pair,
            valid,
            PAIRS,
            TOP_K,
            HAS_SHARED,
        )
    else:
        local = gl.amd.cdna4.buffer_load(
            input_ptr.to(words, bitcast=True), row * PAIRS + pair, mask=valid
        )
    local = _iris_sanitize_lamport_bf16x2(local)
    local_base = _iris_group_heap_base(RANK, heaps)
    scatter_offset = scatter_ptr.to(gl.uint64) - local_base
    if owner != RANK:
        destination = gl.multiple_of(
            (_iris_group_heap_base(owner, heaps) + scatter_offset).to(words), 16
        )
        gl.amd.cdna4.buffer_store(
            local,
            destination,
            RANK * PEER_STRIDE + slot * PAIRS + pair,
            mask=valid,
            cache=PEER_SIGNAL_STORE_CACHE,
        )
    else:
        mailbox = scatter_ptr.to(words, bitcast=True)
        offsets = slot * PAIRS + pair
        received = ()
        for _ in gl.static_range(1, WORLD_SIZE):
            received += (gl.zeros_like(local),)
        waiting = True
        while waiting:
            # Issue every peer's read before checking any; arrived words stay
            # unchanged until this owner restores them, so retries reread all.
            missing = gl.zeros_like(index)
            loaded = ()
            for delta in gl.static_range(1, WORLD_SIZE):
                peer = (RANK + delta) % WORLD_SIZE
                arrived = gl.amd.cdna4.buffer_load(
                    mailbox, peer * PEER_STRIDE + offsets, mask=valid, cache=".cv"
                )
                loaded += (arrived,)
                # Payload words never carry negative zero in the high half.
                missing |= ((arrived >> 16) == 0x8000).to(gl.int32)
            received = loaded
            waiting = _iris_subgroup_any(missing)
        # Widening BF16 to FP32 places its bits in the high half of the word.
        for peer in gl.static_range(0, WORLD_SIZE):
            if peer == RANK:
                term = local
            else:
                term = received[(peer - RANK + WORLD_SIZE) % WORLD_SIZE - 1]
            even = (term << 16).to(gl.float32, bitcast=True)
            odd = (term & 0xFFFF0000).to(gl.float32, bitcast=True)
            if peer == 0:
                sum_even = even
                sum_odd = odd
            else:
                sum_even += even
                sum_odd += odd
        reduced = _iris_sanitize_lamport_bf16x2(_iris_pack_bf16x2(sum_even, sum_odd))
        empty = gl.full(index.shape, 0x80000000, gl.uint32, layout)
        for delta in gl.static_range(1, WORLD_SIZE):
            peer = (RANK + delta) % WORLD_SIZE
            gl.amd.cdna4.buffer_store(
                empty, mailbox, peer * PEER_STRIDE + offsets, mask=valid, cache=".wt"
            )
        # The restored markers must land before any peer can see the reduced
        # row: that is its permission to reuse this slot.
        WAIT_STORES()
        gather_offset = gather_ptr.to(gl.uint64) - local_base
        for delta in gl.static_range(0, WORLD_SIZE):
            peer = (RANK + delta) % WORLD_SIZE
            destination = gl.multiple_of(
                (_iris_group_heap_base(peer, heaps) + gather_offset).to(words), 16
            )
            gl.amd.cdna4.buffer_store(
                reduced,
                destination,
                row * PAIRS + pair,
                mask=valid,
                cache=PEER_SIGNAL_STORE_CACHE,
            )


@gluon.jit
def _iris_fp8_group_quantize(
    normed,
    offsets,
    in_row,
    fp8_out_ptr,
    fp8_scales_ptr,
    row,
    WIDTH: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Quantize one BF16 row per contiguous column group to FP8 E4M3.

    Bitwise the standalone token-group quantizer (``fp8_group_quantize_into``),
    run on the BF16 values just stored. The scales' type selects its form.
    FP32: ``scale = max(amax, 1e-10) / 448`` per 128 columns, ``code =
    e4m3(clamp(y * (1 / scale), -448, 448))``. UE8M0 bytes: ``scale`` is the
    power of two at or above ``max(amax, 1e-4) / 448`` per 32 columns, ``code
    = e4m3(y * (1 / scale))``. A wave holds whole groups (it covers at least
    128 columns), so the group max needs no shared memory. Groups past
    ``WIDTH`` are padding and are not stored.
    """
    UE8M0: gl.constexpr = fp8_scales_ptr.dtype.element_ty == gl.uint8
    GROUP: gl.constexpr = 32 if UE8M0 else 128
    GROUPS: gl.constexpr = BLOCK // GROUP
    gl.static_assert(WIDTH % GROUP == 0 and BLOCK % GROUP == 0)
    values = gl.reshape(normed.to(gl.float32), [GROUPS, GROUP])
    if UE8M0:
        amax = gl.maximum(gl.max(gl.abs(values), 1), 1e-4)
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        scale = exponent.to(gl.uint8)
        inverse_scale = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        codes = values * inverse_scale[:, None]
    else:
        scale = gl.maximum(gl.max(gl.abs(values), 1), 1e-10) / 448.0
        inverse_scale = 1.0 / scale
        codes = gl.clamp(values * inverse_scale[:, None], -448.0, 448.0)
    gl.amd.cdna4.buffer_store(
        codes.to(gl.float8e4nv),
        fp8_out_ptr,
        gl.reshape(offsets, [GROUPS, GROUP]),
        mask=gl.reshape(in_row, [GROUPS, GROUP]),
    )
    group = gl.arange(0, GROUPS, layout=gl.SliceLayout(1, values.type.layout))
    gl.amd.cdna4.buffer_store(
        scale,
        fp8_scales_ptr,
        row * (WIDTH // GROUP) + group,
        mask=group < WIDTH // GROUP,
    )


@gluon.jit
def _iris_residual_rmsnorm_finish(
    gather_ptr,
    residual_ptr,
    weight_ptr,
    norm_out_ptr,
    residual_out_ptr,
    fp8_out_ptr,
    fp8_scales_ptr,
    row,
    WIDTH: gl.constexpr,
    EPS: gl.constexpr,
    ELEMENTS_PER_THREAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    FP8_OUT: gl.constexpr,
):
    """Wait for a reduced row, then add the residual and normalize it.

    The row is laid out over ``BLOCK`` columns, the power of two the lanes
    cover; columns past ``WIDTH`` load as zeros and are neither awaited nor
    stored. With ``FP8_OUT`` the stored BF16 row is also quantized per
    column group (``_iris_fp8_group_quantize``).
    """
    PAIRS: gl.constexpr = WIDTH // 2
    THREADS: gl.constexpr = 64 * NUM_WARPS
    BLOCK: gl.constexpr = THREADS * ELEMENTS_PER_THREAD
    WORDS: gl.constexpr = ELEMENTS_PER_THREAD // 2
    gl.static_assert(WIDTH <= BLOCK)
    layout: gl.constexpr = gl.BlockedLayout(
        [ELEMENTS_PER_THREAD], [64], [NUM_WARPS], [0]
    )
    word_layout: gl.constexpr = gl.BlockedLayout(
        [1, WORDS], [64, 1], [NUM_WARPS, 1], [1, 0]
    )
    # Overlap the residual and weight reads with the wait.
    columns = gl.arange(0, BLOCK, layout=layout)
    in_row = columns < WIDTH
    offsets = row * WIDTH + columns
    residual = gl.amd.cdna4.buffer_load(
        residual_ptr, offsets, mask=in_row, other=0.0
    ).to(gl.float32)
    weight = gl.amd.cdna4.buffer_load(weight_ptr, columns, mask=in_row, other=0.0).to(
        gl.float32
    )
    lane = gl.arange(0, THREADS, layout=gl.SliceLayout(1, word_layout))
    word = gl.arange(0, WORDS, layout=gl.SliceLayout(0, word_layout))
    pair = lane[:, None] * WORDS + word[None, :]
    pair_in_row = pair < PAIRS
    word_offsets = row * PAIRS + pair
    mailbox = gather_ptr.to(gl.pointer_type(gl.uint32), bitcast=True)
    words = gl.amd.cdna4.buffer_load(
        mailbox, word_offsets, mask=pair_in_row, other=0, cache=".cv"
    )
    missing = gl.max(((words >> 16) == 0x8000).to(gl.int32), 1)
    while _iris_subgroup_any(missing):
        words = gl.amd.cdna4.buffer_load(
            mailbox, word_offsets, mask=pair_in_row, other=0, cache=".cv"
        )
        missing = gl.max(((words >> 16) == 0x8000).to(gl.int32), 1)
    gl.amd.cdna4.buffer_store(
        gl.full_like(words, 0x80000000),
        mailbox,
        word_offsets,
        mask=pair_in_row,
        cache=".wt",
    )
    even = (words << 16).to(gl.float32, bitcast=True)
    odd = (words & 0xFFFF0000).to(gl.float32, bitcast=True)
    reduced = gl.convert_layout(gl.reshape(gl.join(even, odd), [BLOCK]), layout)
    total = reduced + residual
    gl.amd.cdna4.buffer_store(
        total.to(gl.bfloat16), residual_out_ptr, offsets, mask=in_row
    )
    total *= gl.rsqrt(gl.sum(total * total, 0) / WIDTH + EPS)
    normed = (total * weight).to(gl.bfloat16)
    gl.amd.cdna4.buffer_store(normed, norm_out_ptr, offsets, mask=in_row)
    if FP8_OUT:
        _iris_fp8_group_quantize(
            normed, offsets, in_row, fp8_out_ptr, fp8_scales_ptr, row, WIDTH, BLOCK
        )


@cached_launch
@gluon.jit(launch_metadata=_residual_rmsnorm_metadata, do_not_specialize=["rows"])
def iris_lamport_residual_rmsnorm(
    input_ptr,
    residual_ptr,
    weight_ptr,
    norm_out_ptr,
    residual_out_ptr,
    scatter_ptr,
    gather_ptr,
    heaps,
    rows,
    route_weights_ptr,
    shared_ptr,
    fp8_out_ptr,
    fp8_scales_ptr,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    MAX_LOCAL_ROWS: gl.constexpr,
    EPS: gl.constexpr,
    CHUNKS: gl.constexpr,
    ELEMENTS_PER_THREAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
    MOE_COMBINE: gl.constexpr,
    TOP_K: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    FP8_OUT: gl.constexpr,
):
    """All-reduce BF16 rows across TP4/TP8, then add the residual and RMSNorm.

    Grid (rows, CHUNKS + 1). Workgroups (row, c < CHUNKS) move column chunk c
    of the row: a non-owner pushes its partial to the row's owner, the owner
    reduces and broadcasts it. Workgroup (row, CHUNKS) waits for the reduced
    row, then writes ``residual_out = bf16(sum + residual)`` and
    ``norm_out = bf16(rmsnorm(sum + residual) * weight)`` from the FP32 sum,
    and with ``FP8_OUT`` also ``norm_out`` quantized per column group into FP8
    codes ``[rows, WIDTH]`` and FP32 scales ``[rows, WIDTH // 128]`` or UE8M0
    scales ``[rows, WIDTH // 32]``.
    The normalizing workgroups are dispatched last, so the chunk workgroups
    they and the owners wait for are never stuck behind them. Negative zero
    is sent as zero. With ``MOE_COMBINE``, ``input_ptr`` holds a MoE layer's
    deferred BF16 route rows ``[rows * TOP_K, WIDTH]`` (``shared_ptr`` its
    ``[rows, WIDTH]`` shared-expert rows with ``HAS_SHARED``) and each rank's
    partial is their finalize (see ``LamportResidualRMSNorm.run_moe_combine``).
    """
    gl.static_assert(len(heaps) == 4 or len(heaps) == 8)
    row = gl.program_id(0)
    role = gl.program_id(1)
    if role == CHUNKS:
        _iris_residual_rmsnorm_finish(
            gather_ptr,
            residual_ptr,
            weight_ptr,
            norm_out_ptr,
            residual_out_ptr,
            fp8_out_ptr,
            fp8_scales_ptr,
            row,
            WIDTH,
            EPS,
            ELEMENTS_PER_THREAD,
            NUM_WARPS,
            FP8_OUT,
        )
    else:
        _iris_residual_rmsnorm_chunk(
            input_ptr,
            route_weights_ptr,
            shared_ptr,
            scatter_ptr,
            gather_ptr,
            heaps,
            row,
            role,
            rows,
            RANK,
            WIDTH,
            MAX_LOCAL_ROWS,
            CHUNKS,
            NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE,
            WAIT_STORES,
            MOE_COMBINE,
            TOP_K,
            HAS_SHARED,
        )
