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

"""One-launch exchange and merge of the head-sharded DCP attention partials.

Every rank of an eight-rank KVP group holds BF16 latent partials and
natural-log LSEs of all ``8 * heads`` gathered query heads over its own KV
pages. Rank ``d`` keeps heads ``d * heads .. (d + 1) * heads``, merged over the
eight sources, and over a ninth partial of its own when it gives one, with the
bits of ``dispatch_dcp_attention_partials``, an all-to-all and
``combine_dcp_attention_partials``.

The hand-off protocol is in the ops README (gfx950 DCP partials merge).
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, release_wait_vmem
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_value import (
    LATENT,
    WORLD,
    _peer_base,
    _put_word,
    _source_weights,
    _thread_ids,
    _wait_words,
)
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail.peer_memory import PeerBuffer

cdna4 = gl.amd.cdna4

# One record a wave: 256 words of BF16 pairs, 16 bytes a lane and access.
_NUM_WARPS = 4
# Period of the realtime clock, which the wait for the peers reads.
_TICK_NS = 10
_WORDS = gl.constexpr(LATENT // 2)


def _control_bytes(max_records: int) -> int:
    """One int32 flag per program and source rank."""
    return -(-triton.cdiv(max_records, _NUM_WARPS) * WORLD * 4 // 256) * 256


def _slot_bytes(max_records: int) -> int:
    """Every source's records: their latents, then their LSEs."""
    return WORLD * max_records * (_WORDS.value + 1) * 4


def dcp_partials_merge_supported(heads: int, latent: int, rows: int) -> bool:
    """Whether the merge has this width and its int32 offsets span a slot."""
    return (
        latent == LATENT
        and heads > 0
        and rows > 0
        and _slot_bytes(heads * rows) < 2**31
    )


def _launch_metadata(grid, kernel, args):
    records = args["records"] * args["WORLD_SIZE"]
    return {
        "name": kernel.name,
        # Partials and LSEs read, pushed and read back, and the merged output.
        "bytes": 3 * records * (LATENT * 2 + 4) + args["records"] * LATENT * 2,
    }


@gluon.jit
def _record_offsets(first, col):
    """Word offsets of one record a wave from ``first``, in 16-byte runs."""
    return gl.max_contiguous(
        gl.multiple_of(first[:, None] + col[None, :], [1, 4]), [1, 4]
    )


@gluon.jit
def _box(base, SLOT_BYTES: gl.constexpr):
    return cdna4.buffer.make_buffer_descriptor(
        gl.multiple_of(base.to(gl.pointer_type(gl.int32)), 16), SLOT_BYTES
    )


@gluon.jit(
    launch_metadata=_launch_metadata,
    # One binary a rank serves every row count and stride.
    do_not_specialize=[
        "records",
        "x_row_stride",
        "x_head_stride",
        "lse_row_stride",
        "local_row_stride",
        "local_head_stride",
        "local_lse_row_stride",
        "timeout_ticks",
    ],
    # Single-word loads: rows of a few heads may start at any word.
    do_not_specialize_on_alignment=["lse_ptr", "local_lse_ptr"],
)
def gluon_mla_dcp_merge_gfx950(
    x_ptr,
    lse_ptr,
    out_ptr,
    peers,
    records,
    x_row_stride,
    x_head_stride,
    lse_row_stride,
    local_ptr,
    local_lse_ptr,
    local_row_stride,
    local_head_stride,
    local_lse_row_stride,
    timeout_ticks,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    HEADS: gl.constexpr,
    MAX_RECORDS: gl.constexpr,
    CONTROL_BYTES: gl.constexpr,
    SLOT_BYTES: gl.constexpr,
    MIN_NORMAL: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Push every peer's records, then merge this rank's.

    ``x_ptr`` holds BF16 pairs ``[rows, WORLD_SIZE * HEADS, 256]`` and
    ``lse_ptr`` FP32 bits ``[rows, WORLD_SIZE * HEADS]``, both int32 with
    strides in words. ``out_ptr`` receives ``records = rows * HEADS`` contiguous
    records of BF16 pairs. ``peers`` are the ranks' buffer addresses.
    ``local_ptr`` and ``local_lse_ptr``, or None, hold one more partial of this
    rank's heads, ``[rows, HEADS]``, which merges last and is not exchanged.
    ``timeout_ticks`` limits the wait for the peers (``_wait_words``).
    """
    LSES: gl.constexpr = WORLD_SIZE * MAX_RECORDS * _WORDS
    pid = gl.program_id(0)
    own = peers[RANK].to(gl.uint64)
    own_ctl = own.to(gl.pointer_type(gl.int32))
    own_ctl_desc = cdna4.buffer.make_buffer_descriptor(own_ctl, CONTROL_BYTES)
    seq = gl.load(own_ctl + pid * WORLD_SIZE + RANK, volatile=True) + 1
    slot_offset = CONTROL_BYTES + (seq & 1).to(gl.uint64) * SLOT_BYTES

    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [NUM_WARPS, 1], [1, 0])
    col = gl.arange(0, _WORDS, layout=gl.SliceLayout(0, layout))
    record = pid * NUM_WARPS + gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, layout))
    live = record < records
    mask = live[:, None] & (col[None, :] >= 0)
    row, head = record // HEADS, record % HEADS
    # Each wave's first lane sends its record's LSEs.
    tid = _thread_ids(NUM_WARPS)
    sent = pid * NUM_WARPS + tid // 64
    sends = (tid % 64 == 0) & (sent < records)
    sent_row, sent_head = sent // HEADS, sent % HEADS

    last_row = records // HEADS - 1
    last_head = WORLD_SIZE * HEADS - 1
    x_desc = cdna4.buffer.make_buffer_descriptor(
        gl.multiple_of(x_ptr, 16),
        (last_row * x_row_stride + last_head * x_head_stride + _WORDS) * 4,
    )
    # Buffer loads: plain ones become one scalar load after the other here.
    lse_desc = cdna4.buffer.make_buffer_descriptor(
        lse_ptr, (last_row * lse_row_stride + last_head + 1) * 4
    )
    latents, lse_bits = (), ()
    for step in gl.static_range(WORLD_SIZE):
        # Programs start at different peers, which spreads the links.
        owner = RANK
        if step > 0:
            owner = (RANK + 1 + (pid + step - 1) % (WORLD_SIZE - 1)) % WORLD_SIZE
        first = row * x_row_stride + (owner * HEADS + head) * x_head_stride
        latents += (cdna4.buffer.load(x_desc, _record_offsets(first, col), mask=mask),)
        lse_bits += (
            cdna4.buffer.load(
                lse_desc,
                sent_row * lse_row_stride + owner * HEADS + sent_head,
                mask=sends,
            ),
        )
    own_lse = cdna4.buffer.load(
        lse_desc, row * lse_row_stride + RANK * HEADS + head, mask=live
    )
    if local_ptr is not None:
        last_row_words = last_row * local_row_stride + (HEADS - 1) * local_head_stride
        local_desc = cdna4.buffer.make_buffer_descriptor(
            gl.multiple_of(local_ptr, 16), (last_row_words + _WORDS) * 4
        )
        first = row * local_row_stride + head * local_head_stride
        local_words = cdna4.buffer.load(
            local_desc, _record_offsets(first, col), mask=mask
        )
        local_lse_desc = cdna4.buffer.make_buffer_descriptor(
            local_lse_ptr, (last_row * local_lse_row_stride + HEADS) * 4
        )
        local_lse = cdna4.buffer.load(
            local_lse_desc, row * local_lse_row_stride + head, mask=live
        )
    there = _record_offsets((RANK * MAX_RECORDS + record) * _WORDS, col)
    for step in gl.static_range(1, WORLD_SIZE):
        owner = (RANK + 1 + (pid + step - 1) % (WORLD_SIZE - 1)) % WORLD_SIZE
        box = _box(_peer_base(peers, owner) + slot_offset, SLOT_BYTES)
        cdna4.buffer.store(latents[step], box, there, mask=mask, scope="sys")
        cdna4.buffer.store(
            lse_bits[step],
            box,
            LSES + RANK * MAX_RECORDS + sent,
            mask=sends,
            scope="sys",
        )

    release_wait_vmem()
    gl.barrier()
    for step in gl.static_range(WORLD_SIZE):
        ctl = _peer_base(peers, (RANK + pid + step) % WORLD_SIZE)
        ctl_desc = cdna4.buffer.make_buffer_descriptor(
            ctl.to(gl.pointer_type(gl.int32)), CONTROL_BYTES
        )
        _put_word(ctl_desc, pid * WORLD_SIZE + RANK, seq, NUM_WARPS)
    _wait_words(
        own_ctl_desc, pid * WORLD_SIZE, WORLD_SIZE, seq, timeout_ticks, NUM_WARPS
    )

    box = _box(own + slot_offset, SLOT_BYTES)
    lses, words = (), ()
    for source in gl.static_range(WORLD_SIZE):
        if source == RANK:
            bits, word = own_lse, latents[0]
        else:
            at = source * MAX_RECORDS + record
            bits = cdna4.buffer.load(box, LSES + at, mask=live, scope="sys")
            word = cdna4.buffer.load(
                box, _record_offsets(at * _WORDS, col), mask=mask, scope="sys"
            )
        lse = bits.to(gl.float32, bitcast=True)
        lses += (gl.where(lse == float("inf"), -float("inf"), lse),)
        words += (word,)
    if local_ptr is not None:
        lse = local_lse.to(gl.float32, bitcast=True)
        lses += (gl.where(lse == float("inf"), -float("inf"), lse),)
        words += (local_words,)
    weights = _source_weights(lses, MIN_NORMAL)
    low = gl.zeros([NUM_WARPS, _WORDS], gl.float32, layout)
    high = gl.zeros([NUM_WARPS, _WORDS], gl.float32, layout)
    for source in gl.static_range(len(lses)):
        weight = weights[source][:, None]
        empty = (lses[source] == -float("inf"))[:, None]
        # BF16 bits are the upper half of the FP32 they widen to.
        value = (words[source] << 16).to(gl.float32, bitcast=True)
        low = low + gl.where(empty, 0.0, value) * weight
        value = (words[source] & -65536).to(gl.float32, bitcast=True)
        high = high + gl.where(empty, 0.0, value) * weight
    low_bits = low.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int32)
    high_bits = high.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.int32)
    out_desc = cdna4.buffer.make_buffer_descriptor(
        gl.multiple_of(out_ptr, 16), records * _WORDS * 4
    )
    cdna4.buffer.store(
        low_bits | (high_bits << 16),
        out_desc,
        _record_offsets(record * _WORDS, col),
        mask=mask,
    )


def _mergeable(partials: torch.Tensor, lse: torch.Tensor, heads: int) -> bool:
    """Whether the kernel reads these ``heads`` heads: BF16 512-wide partials in
    whole 16-byte runs and unit-stride FP32 LSEs."""
    return (
        partials.dtype == torch.bfloat16
        and partials.dim() == 3
        and partials.shape[1:] == (heads, LATENT)
        and partials.stride(2) == 1
        and partials.stride(0) % 8 == 0
        and partials.stride(1) % 8 == 0
        and lse.dtype == torch.float32
        and lse.shape == partials.shape[:2]
        and lse.stride(1) == 1
    )


def _addressable(tensor: torch.Tensor, align: int, device: torch.device) -> bool:
    """Whether the kernel's loads reach ``tensor`` with int32 byte offsets."""
    last = sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
    return (
        tensor.device == device
        and tensor.data_ptr() % align == 0
        and (last + 1) * tensor.element_size() < 2**31
    )


class GluonDcpPartialsMerge:
    """An eight-rank KVP group's exchange and merge of attention partials.

    Holds this rank's uncached peer buffer (a control block and two slots) and
    every rank's buffer address. Construction is collective over ``group``, a
    CPU (gloo) group of the eight ranks, before graph capture. Every rank then
    makes the same calls in the same order on one stream. A call whose peers do
    not come within the timeout makes the rank's next runtime call raise an
    illegal memory access.

    Attributes:
        heads: Local query heads per rank.
        max_rows: Maximum rows accepted by one call.
        timeout_ns: Longest wait of a call for its peers.
        rank: This rank's index in the eight-rank group.
        peers: Owner of this rank's peer-visible control block and slots.
        addresses: Device addresses of every rank's peer allocation.
    """

    def __init__(
        self,
        group,
        rank: int,
        device: torch.device,
        *,
        heads: int,
        max_rows: int,
        timeout_ns: int,
    ):
        """Collectively allocate the group's peer buffers.

        Args:
            group: CPU process group called collectively by all eight ranks.
            rank: This rank's index in ``group``.
            device: Device on which this rank allocates its peer buffer.
            heads: Local query heads on every rank.
            max_rows: Row capacity imposed on every call.
            timeout_ns: Longest wait of a call for its peers, in nanoseconds.
        """
        if group.size() != WORLD:
            raise ValueError(
                f"the DCP partials merge runs on {WORLD} ranks, got {group.size()}"
            )
        if not dcp_partials_merge_supported(heads, LATENT, max_rows):
            raise ValueError(
                f"the DCP partials merge cannot serve {heads} heads x {max_rows} rows"
            )
        self.heads = heads
        self.max_rows = max_rows
        self.timeout_ns = timeout_ns
        self.rank = rank
        records = heads * max_rows
        self.peers = PeerBuffer(
            _control_bytes(records) + 2 * _slot_bytes(records),
            group,
            rank,
            WORLD,
            device,
        )
        self.addresses = tuple(self.peers.addresses.tolist())
        # Both binaries compile here, without a launch, so that no call does: a launch
        # on some ranks only would move their call numbers. The operands only
        # lend their dtypes and alignment.
        partials = self.peers.bytes[: WORLD * heads * LATENT * 2].view(
            1, WORLD * heads, 2 * LATENT
        )
        lse = self.peers.bytes[: WORLD * heads * 4].view(torch.float32).view(1, -1)
        own = (partials[:, :heads].view(torch.bfloat16), lse[:, :heads])
        for local_partial in (None, own):
            _, args, options = self._launch(
                partials.view(torch.bfloat16), lse, local_partial, own[0]
            )
            compile_ahead(gluon_mla_dcp_merge_gfx950, *args, **options)
        torch.cuda.synchronize(device)

    def serves(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        local_partial: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> bool:
        """Whether :meth:`merge` takes these operands.

        Every rank of a call must get the same answer, or the group hangs. It
        does: the answer reads host values only, and the ranks run one batch
        through one model, so rows, dtypes and shapes are equal. The strides
        may differ, but a core's rows and heads are whole 512-wide partials.
        A local partial is not part of the exchange: a rank that has none
        still answers True, and its peers do not notice.
        """
        return (
            0 < partials.shape[0] <= self.max_rows
            and _mergeable(partials, lse, WORLD * self.heads)
            and (
                local_partial is None
                or (
                    local_partial[0].shape[0] == partials.shape[0]
                    and _mergeable(*local_partial, self.heads)
                )
            )
        )

    def merge(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        local_partial: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Merge every rank's partials of this rank's heads.

        Args:
            partials: BF16 ``[rows, 8 * heads, 512]`` that :meth:`serves` takes.
            lse: Their FP32 natural-log LSEs, ``[rows, 8 * heads]``.
            local_partial: One more BF16 partial ``[rows, heads, 512]`` of this
                rank's heads and its FP32 LSE ``[rows, heads]``, merged as a
                ninth source without an exchange, or None.

        Returns:
            A new contiguous BF16 ``[rows, heads, 512]``: the bits of the
            records all-to-all and ``combine_dcp_attention_partials``.
        """
        if not self.serves(partials, lse, local_partial):
            raise ValueError("the DCP partials merge does not serve these operands")
        # Not in serves(): an address is this rank's own, and the ranks' answers
        # must be equal.
        for x, x_lse in ((partials, lse), local_partial or (partials, lse)):
            device = self.peers.bytes.device
            if not (_addressable(x, 16, device) and _addressable(x_lse, 4, device)):
                raise ValueError("the DCP partials merge cannot address these operands")
        out = partials.new_empty((partials.shape[0], self.heads, LATENT))
        grid, args, options = self._launch(partials, lse, local_partial, out)
        gluon_mla_dcp_merge_gfx950[(grid,)](*args, **options)
        return out

    def _launch(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        local_partial: tuple[torch.Tensor, torch.Tensor] | None,
        out: torch.Tensor,
    ) -> tuple[int, tuple, dict]:
        """The grid, arguments and options of one call into contiguous ``out``."""
        records = out.shape[0] * self.heads
        max_records = self.max_rows * self.heads
        local_args = (None, None, 0, 0, 0)
        if local_partial is not None:
            local, local_lse = local_partial
            local_args = (
                local.view(torch.int32),
                local_lse.view(torch.int32),
                local.stride(0) // 2,
                local.stride(1) // 2,
                local_lse.stride(0),
            )
        args = (
            partials.view(torch.int32),
            lse.view(torch.int32),
            out.view(torch.int32),
            self.addresses,
            records,
            partials.stride(0) // 2,
            partials.stride(1) // 2,
            lse.stride(0),
            *local_args,
            self.timeout_ns // _TICK_NS,
        )
        options = {
            "RANK": self.rank,
            "WORLD_SIZE": WORLD,
            "HEADS": self.heads,
            "MAX_RECORDS": max_records,
            "CONTROL_BYTES": _control_bytes(max_records),
            "SLOT_BYTES": _slot_bytes(max_records),
            "MIN_NORMAL": torch.finfo(torch.float32).tiny,
            "NUM_WARPS": _NUM_WARPS,
            "num_warps": _NUM_WARPS,
            "enable_fp_fusion": False,
            **extern_compile_options(),
        }
        return triton.cdiv(records, _NUM_WARPS), args, options


__all__ = ["GluonDcpPartialsMerge", "dcp_partials_merge_supported"]
