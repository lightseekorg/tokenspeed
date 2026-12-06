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

"""Declarative CUDA-graph replay metadata prep.

Attention backends refill the captured graph's persistent input buffers
before every replay. Recorded eagerly that is a chain of tiny fills, copies
and gathers -- tens of kernel launches for a few kilobytes. A
:class:`PrepTape` records that chain ONCE against the persistent buffers
(pointers never change across replays) and then executes it each step with
one small H2D register upload plus one interpreter launch per stage. Operations
within a stage run independently; call :meth:`PrepTape.barrier` between
operations that have a memory dependency.

Usage::

    tape = PrepTape(device)
    tape.fill(dst, n=Reg.BS, value=-1)
    tape.barrier()
    tape.gather(dst, table, idx, n=Reg.REAL_BS, oob_value=-1)
    tape.copy(dst_view, src_view, n=Reg.REAL_BS)
    tape.filltail(buf_b, live=Reg.REAL_BS, total=Reg.BS, value=0)
    tape.finalize()
    ...
    tape.run({Reg.BS: bs, Reg.REAL_BS: real_bs})   # every replay

All tensors must be int32, contiguous in their last dimension, and outlive
the tape (their addresses are baked into the descriptors). Only int32
metadata is supported -- that is what graph input buffers are made of.
"""

from __future__ import annotations

import enum

import torch

_REG_FLAG = 1 << 62
_FIELDS = 8

_OP_FILL = 0
_OP_COPY = 1
_OP_GATHER = 2
_OP_COPY2D = 3
_OP_FILLTAIL = 4
_OP_STATE_PAGES = 5


class Reg(enum.IntEnum):
    """Well-known register slots; backends may use any int < 16."""

    BS = 0
    REAL_BS = 1
    TOKENS = 2
    USER0 = 8
    USER1 = 9
    USER2 = 10
    USER3 = 11
    USER4 = 12
    USER5 = 13
    USER6 = 14
    USER7 = 15
    # Pointer slots: per-step tensor base addresses (data_ptr) go here.
    PTR0 = 16
    PTR1 = 17
    PTR2 = 18
    PTR3 = 19
    PTR4 = 20
    PTR5 = 21
    PTR6 = 22
    PTR7 = 23
    PTR8 = 24


def _ref(v: "int | Reg") -> int:
    """Encode an immediate or a register reference into a descriptor field.

    Register refs carry the ``2^62`` flag bit with the slot in the low bits;
    real pointers and metadata immediates never reach that bit.
    """
    return (_REG_FLAG | int(v)) if isinstance(v, Reg) else int(v)


def _check(t: torch.Tensor, name: str, *, wide: bool = False) -> torch.Tensor:
    allowed = (torch.int32, torch.int64) if wide else (torch.int32,)
    if t.dtype not in allowed:
        raise TypeError(
            f"{name} must be {' or '.join(str(d) for d in allowed)}, got {t.dtype}"
        )
    if t.stride(-1) != 1:
        raise ValueError(f"{name} must be unit-stride in the last dim")
    return t


class PrepTape:
    """Record metadata operations in explicitly ordered parallel stages.

    Operations within a stage must be independent. Use :meth:`barrier` to start
    a new stream-ordered stage when operations have a memory dependency.
    """

    def __init__(self, device) -> None:
        self._device = torch.device(device)
        self._stages: list[list[list[int]]] = [[]]
        # Each stage's largest destination, which sizes its launch.
        self._extents: list[int] = [0]
        self._keepalive: list[torch.Tensor] = []
        self._descs: torch.Tensor | tuple[torch.Tensor, ...] | None = None
        self._stage_extents: int | tuple[int, ...] = 0
        self._regs_dev = torch.zeros(32, dtype=torch.int64, device=self._device)
        # Sticky register values live here; the host block the async copy reads
        # from is allocated per upload (see run()).
        self._regs_host = torch.zeros(32, dtype=torch.int64)
        # The values _regs_dev holds, as the last upload left them.
        self._regs_values = [0] * 32

    # -- recording ---------------------------------------------------------

    def _row(self, op, dst, src, idx, n, m, stride, scalar) -> None:
        if self._descs is not None:
            raise RuntimeError("tape already finalized")
        for t in (dst, src, idx):
            if isinstance(t, torch.Tensor):
                self._keepalive.append(t)
        self._extents[-1] = max(self._extents[-1], dst.numel())
        self._stages[-1].append(
            [
                op,
                dst.data_ptr() if isinstance(dst, torch.Tensor) else 0,
                src.data_ptr() if isinstance(src, torch.Tensor) else 0,
                idx.data_ptr() if isinstance(idx, torch.Tensor) else 0,
                _ref(n),
                _ref(m),
                int(stride),
                _ref(scalar),
            ]
        )

    def barrier(self) -> None:
        """Start a stream-ordered launch stage after the recorded operations.

        Returns ``None``.
        """
        if self._descs is not None:
            raise RuntimeError("tape already finalized")
        self._stages.append([])
        self._extents.append(0)

    def fill(self, dst: torch.Tensor, n: "int | Reg", value: "int | Reg") -> None:
        """``dst[0:n] = value``."""
        self._row(_OP_FILL, _check(dst, "dst"), None, None, n, 0, 0, value)

    def copy(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        n: "int | Reg",
        src_offset: "int | Reg" = 0,
    ) -> None:
        """``dst[0:n] = src[src_offset : src_offset + n]``."""
        self._row(
            _OP_COPY,
            _check(dst, "dst"),
            _check(src, "src"),
            None,
            n,
            0,
            _ref(src_offset),
            0,
        )

    def gather(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        idx: torch.Tensor,
        n: "int | Reg",
        oob_value: int = -1,
    ) -> None:
        """``dst[i] = src[idx[i]]`` for ``i < n``; ``idx[i] < 0`` writes
        ``oob_value`` (the padded-row contract)."""
        self._row(
            _OP_GATHER,
            _check(dst, "dst"),
            _check(src, "src"),
            _check(idx, "idx"),
            n,
            0,
            0,
            oob_value,
        )

    def copy2d(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        rows: "int | Reg",
        src_cols: "int | Reg",
        pad_value: int = -1,
    ) -> None:
        """Row-wise copy with column padding: ``dst[r, :src_cols] = src[r]``,
        ``dst[r, src_cols:] = pad_value``. ``dst`` is 2-D; ``src`` rows are
        packed at ``src_cols`` stride."""
        d = _check(dst, "dst")
        if d.ndim != 2:
            raise ValueError("copy2d dst must be 2-D")
        self._row(
            _OP_COPY2D,
            d,
            _check(src, "src"),
            None,
            rows,
            src_cols,
            d.stride(0),
            pad_value,
        )

    def filltail(
        self,
        dst: torch.Tensor,
        live: "int | Reg",
        total: "int | Reg",
        value: "int | Reg",
    ) -> None:
        """``dst[live:total] = value`` (padding rows). Accepts int64 ``dst``:
        graph input buffers that index a pool are 64-bit."""
        dst = _check(dst, "dst", wide=True)
        wide = 1 if dst.dtype == torch.int64 else 0
        self._row(_OP_FILLTAIL, dst, None, None, live, total, wide, value)

    def state_pages(
        self,
        state_in: torch.Tensor,
        state_out: torch.Tensor,
        rows_ptr: Reg,
        bs: "int | Reg",
        row_stride: "int | Reg",
    ) -> None:
        """Decode state paging over one group's two-slot block table:
        ``state_in[i] = rows[i, 0] if rows[i, 0] > 0 else rows[i, 1]`` and
        ``state_out[i] = rows[i, 1]``. ``rows`` is a per-step tensor passed
        via a pointer register; ``row_stride`` is its row stride in int32s."""
        self._stages[-1].append(
            [
                _OP_STATE_PAGES,
                _check(state_in, "state_in").data_ptr(),
                _ref(rows_ptr),
                _check(state_out, "state_out").data_ptr(),
                _ref(bs),
                _ref(row_stride),
                0,
                0,
            ]
        )
        self._keepalive += [state_in, state_out]
        self._extents[-1] = max(self._extents[-1], state_in.numel())

    # -- execution ---------------------------------------------------------

    def finalize(self) -> None:
        """Upload the explicitly recorded stages; the tape becomes immutable.

        Operations in each stage share a launch. Stages separated by
        :meth:`barrier` launch in order on the current stream.
        """
        stages = tuple(
            torch.tensor(rows, dtype=torch.int64, device=self._device).view(-1, _FIELDS)
            for rows in self._stages
            if rows
        )
        extents = tuple(
            extent for rows, extent in zip(self._stages, self._extents) if rows
        )
        # Keep the latency-critical one-stage dispatch path unchanged.
        self._descs = stages[0] if len(stages) == 1 else stages
        self._stage_extents = extents[0] if len(extents) == 1 else extents

    def __len__(self) -> int:
        return sum(len(stage) for stage in self._stages)

    def run(self, regs: dict) -> None:
        """Execute the tape with this step's register values.

        Uses one pinned write and async H2D upload, skipped when the registers
        hold the values given already. Operations in a stage run in one
        parallel kernel launch; explicit barriers add ordered launches.

        The staging block is allocated per call and never reused directly. A
        caller dispatches step N+1 before step N commits, so a persistent
        pinned block would let the CPU rewrite an upload still queued behind
        the previous step's work, and the in-flight tape would read the newer
        registers -- the wrong row count, or a pointer to a freed table. The
        caching host allocator only hands a block back once the copy's stream
        event has completed, which is the fence this needs.

        A run that skips the upload reads the device registers the last
        upload wrote, so each run must be ordered after this tape's previous
        run: a caller on another stream waits for it first, or the kernel may
        read registers an earlier upload has not written yet.
        """
        from tokenspeed_kernel.ops.metadata.triton_tape import run_tape

        if self._descs is None:
            raise RuntimeError("finalize() the tape before run()")
        changed = False
        for k, v in regs.items():
            value = v.data_ptr() if isinstance(v, torch.Tensor) else v
            if self._regs_values[int(k)] != value:
                self._regs_values[int(k)] = value
                self._regs_host[int(k)] = value
                changed = True
        if changed:
            staging = torch.empty(32, dtype=torch.int64, pin_memory=True)
            staging.copy_(self._regs_host)
            self._regs_dev.copy_(staging, non_blocking=True)
        run_tape(self._descs, self._regs_dev, self._stage_extents)
