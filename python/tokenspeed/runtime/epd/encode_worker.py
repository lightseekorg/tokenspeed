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

"""The request an EPD encode server's ranks take: one multimodal item to
embed and ship to the prefill ranks that wait for it.

The encode server's frontend sends it to the first encode rank over the
connection that rank dialed; the ranks' host (``ts-host`` in encode mode,
``epd/encode_host.py``) relays, batches and ships it. A frontend can
reserve a complete prompt before it sends the individual items.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from tokenspeed.runtime.engine.io_struct import BaseReq, MsgpackEncoder
from tokenspeed.runtime.multimodal.inputs import MultimodalDataItem

if TYPE_CHECKING:
    from tokenspeed_engine import EncodeSubmission, Frontend


class EncodeRequest(BaseReq, kw_only=True):
    """One encode request: its prefill peers' rendezvous and its item.

    ``bootstrap_host``/``port`` name the encode server's bootstrap server
    and ``bootstrap_room`` the room the prefill ranks receive the item's
    embedding under (one room per item, so one item per request).

    A tagged IPC struct (``BaseReq``): it rides the request channel as
    msgpack, its item's pixels as ext-encoded tensor buffers or SHM handles
    (``ts-wire``'s ``EncodeRequest`` decodes it on the host).
    """

    request_id: str
    bootstrap_host: str
    bootstrap_port: int
    bootstrap_room: int
    items: list[MultimodalDataItem]


def _inline_frames(requests: list[EncodeRequest]) -> list[list[bytes]]:
    encoder = MsgpackEncoder()
    # The encoder borrows memoryviews. Own a snapshot for the async sends.
    return [[bytes(frame) for frame in encoder.encode(request)] for request in requests]


async def submit_encode_inputs(
    frontend: Frontend, requests: list[EncodeRequest]
) -> EncodeSubmission:
    """Reserve a prompt and start its inline sends to a single encoder.

    Pass one prepared CPU input per room and keep its tensors unchanged
    until this coroutine returns. Await the submission's wait_sent() once
    alongside prefill. Call withdraw() if the prompt fails before delivery.
    """
    import torch

    sizes = []
    for request in requests:
        if len(request.items) != 1:
            raise ValueError("each encode request must carry one item")
        item = request.items[0]
        if item.feature is None or item.feature_shm is not None:
            raise ValueError("expected inline encoder inputs")
        if item.encoded is not None or item.encoded_deepstack is not None:
            raise ValueError("an encoder input cannot supply encoded outputs")
        tensors = [item.feature, *item.model_specific_data.values()]
        if any(isinstance(t, torch.Tensor) and t.device.type != "cpu" for t in tensors):
            raise ValueError("encoder inputs must be on CPU")
        sizes.append(sum(t.nbytes for t in tensors))

    reservation = frontend.try_reserve_inputs(sizes)
    try:
        # Keep the executor queue bounded by the same reservation. On
        # cancellation, let the reader finish before returning its tensors.
        pending = asyncio.get_running_loop().run_in_executor(
            None, _inline_frames, requests
        )
        try:
            frames = await asyncio.shield(pending)
        except asyncio.CancelledError:
            while not pending.done():
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not pending.cancelled():
                pending.exception()
            raise
        return reservation.submit(frames)
    finally:
        reservation.close()
