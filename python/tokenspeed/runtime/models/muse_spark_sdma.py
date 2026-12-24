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


"""Opt-in, single-stream Muse TP8 sorted-expert exchange."""

import logging
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from tokenspeed.runtime.distributed.comm_backend.registry import (
    register_comm_lifecycle_owner,
)
from tokenspeed.runtime.utils.env import envs

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.muse_spark.staged import StagedRoutes

log = logging.getLogger(__name__)
_ROWS = 24576
_LAYERS = 60
_TP = 8


def _transport():
    """Probe the optional transport before creating the Iris heap."""
    try:
        from tokenspeed_kernel.ops.communication._iris.muse_spark import staged

        if staged.supported():
            return staged
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        log.warning("No compatible Iris SDMA engine", exc_info=True)
    return None


def reserve(host_group, device_group, *, eligible: bool):
    """Select the same path on every rank before reserving the symmetric heap."""
    enabled = envs.TOKENSPEED_MUSE_TP8_SDMA.get()
    transport = _transport() if enabled and eligible else None
    votes = torch.tensor(
        [enabled, transport is not None], device="cpu", dtype=torch.int32
    )
    dist.all_reduce(votes, group=host_group)
    intent, ready = votes.tolist()
    if not intent:
        return None
    if intent != _TP:
        raise RuntimeError("Inconsistent Muse SDMA mode across ranks")
    if ready != _TP:
        log.warning("Muse SDMA unavailable, retaining the standard exchange")
        return None
    transport.reserve()
    return StagedExperts(transport, device_group)


class StagedExperts:
    """Own a single-stream plan and retire its status with the serving step."""

    def __init__(self, transport, group):
        self._transport = transport
        self.group = group
        self._stream = None
        self._exchange: StagedRoutes | None = None
        self._mlps = ()
        self._pending = self._batches = 0
        self.armed = False

    def _status(self, *, mismatched: torch.Tensor | None = None):
        # A prior layer can fail even when the last window succeeded.
        code = self._exchange.plan.deferred_error_code()
        status = code.ne(0).long()
        if mismatched is not None:
            status.add_(mismatched.long() * 2)
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.group)
        return status.to("cpu", non_blocking=True)

    @torch.no_grad()
    def bind(self, mlps, state):
        rank = dist.get_rank()
        valid = (
            len(mlps) == _LAYERS
            and state.can_gather_expert_intermediate(_ROWS)
            and all(
                m.iris_state is state
                and m.tp_rank == rank
                and m.tp_size == _TP
                and m.ep_size == 1
                and m.expert_quant_kind == "mxfp4"
                and m.num_experts == 256
                and m.topk == 8
                and m.down_columns is not None
                and m.down_columns.width == 512
                and m.down_columns.prepared is not None
                for m in mlps
            )
        )
        ok = torch.tensor([valid], device="cuda", dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group)
        if not ok.item():
            raise RuntimeError("Unexpected TP8 staged expert layout")
        self._mlps = tuple(mlps)
        self._exchange = self._transport.StagedRoutes(rank)
        register_comm_lifecycle_owner(self)
        # Preparation runs on the startup stream. Serving takes ownership
        # only after startup validation synchronizes all plan and consumer work.
        self._warm()
        for mlp in mlps:
            mlp._sdma_owner = self
        log.info(
            f"Muse SDMA ready on rank {rank}, {self._transport.AREA_BYTES} data and scale bytes"
        )
        return self

    def _warm(self):
        # Run the exchange once against the normal gather with the first
        # layer's actual weights. The remaining layers share the same layout.
        mlp = self._mlps[0]
        gen = torch.Generator(device="cuda").manual_seed(2555)
        data = torch.randint(
            256, (_ROWS, 2048), generator=gen, dtype=torch.uint8, device="cuda"
        )
        scale = torch.randint(
            118,
            124,
            (_ROWS // 32, 4096),
            generator=gen,
            dtype=torch.uint8,
            device="cuda",
        ).mT
        scores = torch.full((_ROWS, 8), 0.125, dtype=torch.float32, device="cuda")
        routes = (
            torch.arange(_ROWS * 8, device="cuda", dtype=torch.int32)
            .view(_ROWS, 8)
            .remainder_(256)
        )
        ref = mlp._column_split_combined((data, scale), scores, routes).clone()
        out = mlp._column_split_combined(
            (data, scale), scores, routes, exchange=self._exchange
        )
        match = (
            torch.isfinite(ref).all()
            & ref.ne(0).any()
            & ref.view(torch.int16).eq(out.view(torch.int16)).all()
        )
        status = self._status(mismatched=~match)
        torch.cuda.synchronize()
        if status.item() or self._exchange.plan.round != 2:
            raise RuntimeError(f"Failed Muse SDMA startup validation: {status.item()}")

    def arm(self):
        if self._exchange is None:
            return
        if self.armed or self._pending or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Cannot arm Muse SDMA for capture or an active round")
        stream = torch.cuda.current_stream()
        if self._stream is None:
            self._stream = stream
        if self._stream != stream:
            raise RuntimeError("Muse SDMA requires one serving stream")
        self.armed = True

    def execute(self, layer, q, scores, ids):
        if (
            not self.armed
            or self._pending >= _LAYERS
            or self._mlps[self._pending] is not layer
            or self._stream != torch.cuda.current_stream()
        ):
            raise RuntimeError("Unexpected Muse SDMA layer or stream")
        self._pending += 1
        return layer._column_split_combined(q, scores, ids, exchange=self._exchange)

    def collect(self):
        if not self.armed:
            return None
        if self._pending != _LAYERS or self._stream != torch.cuda.current_stream():
            raise RuntimeError("Incomplete Muse SDMA step")
        self.armed = False
        self._pending = 0
        self._batches += 1
        rounds = self._exchange.plan.round - 1
        if rounds != 1 + self._batches * _LAYERS:
            raise RuntimeError("Incorrect Muse SDMA round progression")
        return self._status()

    def close(self):
        if self._exchange is None:
            return
        torch.cuda.synchronize()
        self._exchange.plan.close()
        for mlp in self._mlps:
            mlp._sdma_owner = None
        self._exchange = None
        self._mlps = ()
        self.armed = False
        log.info(f"Muse SDMA closed after {self._batches} full batches")

    release = close

    def restore(self):
        # Memory saver is excluded. After release the ordinary path remains valid.
        pass
