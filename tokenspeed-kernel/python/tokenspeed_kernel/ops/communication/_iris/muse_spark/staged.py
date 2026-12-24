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


"""Optional rank-major SDMA exchange for the TP8 Muse sorted MXFP4 stages.

Import this module only when probing for prefix waits. The caller must agree on support
across all ranks before reserving storage or creating a plan.
"""

import inspect

import torch
from tokenspeed_kernel._triton import gl, gluon, redirect_triton_to_tokenspeed_triton
from tokenspeed_kernel.ops.communication import _iris

with redirect_triton_to_tokenspeed_triton():
    from iris.device.sdma_utils import bind_sdma_ep
    from iris.experimental.plan import Chunk, Region, TriggeredPlan
    from iris.experimental.plan.gluon import TriggeredView

# 24576 * 8 live routes and the package sorter's fixed padding reservation.
_CAP = 229120
_TP = 8
_SLICE = 256
_SCALE = 16
_STEP = 32768
_DATA_BYTES = _TP * _CAP * _SLICE
AREA_BYTES = _DATA_BYTES + _TP * _CAP * _SCALE


def supported() -> bool:
    """Require prefix waits, deferred errors and a compatible queue layout."""
    return (
        "gfx950"
        in torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
        and _iris._context is None
        and _iris._heap_size is None
        and _iris.maps_world() is not False
        and "blocking" in inspect.signature(TriggeredPlan.wait).parameters
        and "prepare_ahead" in inspect.signature(TriggeredPlan).parameters
        and all(
            hasattr(TriggeredPlan, f)
            for f in (
                "start",
                "prepare_next",
                "wait_prefix",
                "next_round",
                "deferred_error_code",
                "close",
                "chunk_id",
            )
        )
        and hasattr(TriggeredView, "mark_ready")
        and bind_sdma_ep().QUEUE_DEVICE_CTX_SIZE == 6
    )


def reserve() -> None:
    _iris.reserve_heap("muse-tp8-sdma", AREA_BYTES + (1 << 20))


@gluon.jit(do_not_specialize=["index"])
def _chunk_release(view, index, COUNT: gl.constexpr):
    plan = TriggeredView.initialize(view)
    plan.mark_ready(plan.rank * COUNT + index)


class StagedRoutes:
    """A single-stream, reusable seven-chunk all-gather for one model.

    The full logical views carry the whole K and global padded extent. Only
    the windowed consumer may read them: the physical pitch within one rank
    is 256 data bytes and 16 scale bytes, with 32-row scale panels.
    """

    chunks = tuple((s, min(_STEP, _CAP - s)) for s in range(0, _CAP, _STEP))
    windows = ((4, 0, 131072), (6, 131072, 65536), (7, 196608, 32512))

    def __init__(self, rank: int):
        ctx = _iris.existing_context()
        if ctx.get_num_ranks() != _TP or ctx.get_rank() != rank:
            raise RuntimeError("Unexpected Iris TP8 process group")
        area = ctx.zeros((AREA_BYTES,), dtype=torch.uint8)
        data = area[:_DATA_BYTES]
        scale = area[_DATA_BYTES:]
        self.local = (
            data.view(_TP, _CAP, _SLICE)[rank],
            scale.view(_TP, _CAP, _SCALE)[rank],
        )
        self.full = (data.view(_CAP, _TP * _SLICE), scale.view(_CAP, _TP * _SCALE))
        parts = []
        for start, rows in self.chunks:
            offset = rank * _CAP + start
            parts.append(
                Chunk(
                    (
                        Region(offset * _SLICE, rows * _SLICE),
                        Region(_DATA_BYTES + offset * _SCALE, rows * _SCALE),
                    ),
                    writers=1,
                )
            )
        self.plan = TriggeredPlan(ctx, area, parts, timeout=60, prepare_ahead=True)
        self._phase = 0
        self._stream = None
        self._view = None

    def _require(self, phase: int) -> None:
        if self._phase != phase or self._stream != torch.cuda.current_stream():
            raise RuntimeError("Out-of-order or cross-stream Muse exchange")

    def begin(self, data: torch.Tensor, scale: torch.Tensor) -> None:
        if (
            self._phase
            or torch.cuda.is_current_stream_capturing()
            or not self.local[0].is_set_to(data)
            or not self.local[1].is_set_to(scale)
        ):
            raise RuntimeError("Invalid staged gate/up destination or active round")
        self._stream = torch.cuda.current_stream()
        self._view = self.plan.start()
        self._phase = 1

    def publish(self, index: int) -> None:
        self._require(1 + index)
        if not 0 <= index < len(self.chunks):
            raise RuntimeError("Invalid gate/up publication")
        _chunk_release[(1,)](self._view, index, len(self.chunks), num_warps=1)
        self._phase += 1

    def check_input(self, data: torch.Tensor, scale: torch.Tensor) -> None:
        self._require(1 + len(self.chunks))
        if not self.full[0].is_set_to(data) or not self.full[1].is_set_to(scale):
            raise RuntimeError("Staged W2 must read the current exchange area")

    def wait(self, stop: int) -> None:
        index = self._phase - 1 - len(self.chunks)
        if not 0 <= index < len(self.windows) or self.windows[index][0] != stop:
            raise RuntimeError("Out-of-order W2 window")
        self._require(1 + len(self.chunks) + index)
        if stop == len(self.chunks):
            self.plan.wait(blocking=False)
        else:
            self.plan.wait_prefix(stop)
        self._phase += 1

    def finish(self) -> None:
        # The same stream has submitted every reader before the reuse fence.
        self._require(1 + len(self.chunks) + len(self.windows))
        self.plan.prepare_next()
        self.plan.next_round()
        self._phase = 0
        self._view = self._stream = None
