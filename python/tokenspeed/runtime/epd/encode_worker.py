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
import errno
import os
from typing import TYPE_CHECKING

import msgspec

from tokenspeed.runtime.engine.io_struct import BaseReq, MsgpackEncoder, _tensor_bytes
from tokenspeed.runtime.multimodal.inputs import MultimodalDataItem
from tokenspeed.runtime.multimodal.shm_transport import ShmTensorHandle

if TYPE_CHECKING:
    from tokenspeed_engine import EncodeSubmission, Frontend
    from tokenspeed_engine._native import InputReservation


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


def _share_pixels(
    request: EncodeRequest, reservation: InputReservation
) -> EncodeRequest:
    item = request.items[0]
    feature = item.feature
    assert feature is not None
    name, fd = reservation.create_shm(feature.nbytes)
    try:
        # A write reports ENOSPC even if another publisher fills the mount
        # concurrently. Touching a sparse mmap could instead raise SIGBUS.
        with os.fdopen(fd, "wb") as file:
            file.write(_tensor_bytes(feature))
    except OSError as error:
        if error.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        from tokenspeed_engine import EncoderOverloaded

        raise EncoderOverloaded("insufficient space in /dev/shm") from error
    handle = ShmTensorHandle(
        shm_name=name, shape=tuple(feature.shape), dtype=feature.dtype
    )
    shared = msgspec.structs.replace(item, feature=None, feature_shm=handle)
    return msgspec.structs.replace(request, items=[shared])


def _encode_frames(
    requests: list[EncodeRequest], shm: InputReservation | None
) -> list[list[bytes]]:
    encoder = MsgpackEncoder()
    frames = []
    for request in requests:
        if shm is not None:
            request = _share_pixels(request, shm)
        # The encoder borrows memoryviews. Own a snapshot for the async sends.
        frames.append([bytes(frame) for frame in encoder.encode(request)])
    return frames


async def submit_encode_inputs(
    frontend: Frontend, requests: list[EncodeRequest]
) -> EncodeSubmission:
    """Reserve a prompt and start its inline sends to a single encoder.

    Pass one prepared CPU input per room and keep its tensors unchanged
    until this coroutine returns. Await the submission's wait_sent() once
    alongside prefill. Call withdraw() if the prompt fails before delivery.
    """
    return await _submit(frontend, requests, use_shm=False)


async def submit_shm_encode_inputs(
    frontend: Frontend, requests: list[EncodeRequest]
) -> EncodeSubmission:
    """Submit a prompt with pixels in Linux SHM and metadata on the wire.

    The frontend and all encoder ranks must share /dev/shm. Pass the same
    prepared CPU inputs as for submit_encode_inputs(). Keep these unchanged
    until this coroutine returns. Insufficient SHM raises EncoderOverloaded
    before the first item is sent.
    """
    return await _submit(frontend, requests, use_shm=True)


async def _submit(
    frontend: Frontend, requests: list[EncodeRequest], *, use_shm: bool
) -> EncodeSubmission:
    import torch

    sizes = []
    for request in requests:
        if len(request.items) != 1:
            raise ValueError("each encode request must carry one item")
        item = request.items[0]
        if item.feature is None or item.feature_shm is not None:
            raise ValueError("expected unpublished encoder inputs")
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
            None, _encode_frames, requests, reservation if use_shm else None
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
