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

"""Exercise the native input window against a local encoder wire peer."""

import asyncio
import sys
import threading
import time
from pathlib import Path

import msgspec
import pytest
import torch
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed_engine import (
    EncoderInputTooLarge,
    EncoderOverloaded,
    EngineError,
    FrontendListener,
)

from tokenspeed.runtime.cache.embedding_cache import EmbeddingStorage
from tokenspeed.runtime.engine.io_struct import MsgpackDecoder
from tokenspeed.runtime.epd.encode_host import EncodeDataPlane, SendRing
from tokenspeed.runtime.epd.encode_worker import (
    EncodeRequest,
    submit_encode_inputs,
    submit_shm_encode_inputs,
)
from tokenspeed.runtime.multimodal.embedder import EncoderSpec
from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem


def _request(size, room=41):
    return EncodeRequest(
        request_id="image",
        bootstrap_host="localhost",
        bootstrap_port=8998,
        bootstrap_room=room,
        items=[
            MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(0, size - 1)],
                feature=torch.arange(size, dtype=torch.float32).reshape(size, 1),
            )
        ],
    )


@pytest.fixture
def encoder():
    address = "tcp://127.0.0.1:0"
    listener = FrontendListener.bind(
        handshake_address=address,
        input_address=address,
        output_address=address,
        first_engine_index=7,
        num_engines=1,
        routing="bootstrap_room",
        handshake_timeout_s=5,
        send_timeout_s=5,
    )
    pending = listener.accept_encoder(release_timeout_s=30)
    with (
        zmq.Context() as context,
        context.socket(zmq.DEALER) as handshake,
        context.socket(zmq.DEALER) as incoming,
        context.socket(zmq.PUSH) as outgoing,
    ):
        for socket in (handshake, incoming):
            socket.identity = (7).to_bytes(2, "little")
            socket.rcvtimeo = 5000
        handshake.connect(listener.handshake_address)
        handshake.send(msgspec.msgpack.encode({"status": "HELLO"}))
        init = msgspec.msgpack.decode(handshake.recv())
        handshake.send(
            msgspec.msgpack.encode(
                {
                    "status": "READY",
                    "encode_input_window_v1": {"items": 2, "bytes": 2048},
                }
            )
        )
        incoming.connect(init["addresses"]["inputs"][0])
        outgoing.connect(init["addresses"]["outputs"][0])
        incoming.send(msgspec.msgpack.encode({"request_types": ["encode"]}))
        yield pending.wait(), incoming, outgoing


def _wait_for_pending(frontend, count):
    deadline = time.monotonic() + 5
    while frontend.pending_inputs()[0] != count and time.monotonic() < deadline:
        time.sleep(0.001)
    assert frontend.pending_inputs()[0] == count


@pytest.mark.parametrize("submit", [submit_encode_inputs, submit_shm_encode_inputs])
def test_prompt_charges_pixels_and_releases_items_independently(encoder, submit):
    shared = submit is submit_shm_encode_inputs
    if shared and not torch.cuda.is_available():
        pytest.skip("SHM misses need pinned memory")
    frontend, incoming, outgoing = encoder
    requests = [_request(128, 40), _request(256, 41)]
    # A strided view must arrive in logical row order.
    requests[0].items[0].feature = torch.arange(256.0)[::2, None]
    requests[0].items[0].model_specific_data = {"grid": torch.tensor([1, 4, 4])}

    async def send():
        submission = await submit(frontend, requests)

        async def send_inputs():
            await submission.wait_sent()

        async with asyncio.TaskGroup() as group:
            group.create_task(send_inputs())
        return submission

    submission = asyncio.run(send())
    messages = [incoming.recv_multipart() for _ in requests]
    sizes = [sum(map(len, msg[2:])) for msg in messages]
    paths = []
    if shared:
        decoder = MsgpackDecoder(EncodeRequest)
        for i, msg in enumerate(messages):
            original = requests[i].items[0]
            assert original.feature_shm is None
            received = decoder.decode(msg[2:]).items[0]
            assert received.feature is None
            paths.append(Path("/dev/shm", received.feature_shm.shm_name))
            assert paths[-1].stat().st_size == original.feature.nbytes
            sizes[i] += original.feature.nbytes
            for key, tensor in original.model_specific_data.items():
                assert torch.equal(received.model_specific_data[key], tensor)
    assert frontend.pending_inputs() == (2, sum(sizes))

    class Tower:
        num_deepstack_embeddings = 0

        def get_multimodal_encoder_specs(self):
            return {
                Modality.IMAGE: EncoderSpec(
                    lambda items: torch.cat([item.feature for item in items])
                )
            }

    ring = SendRing(
        slots=2, slot_bytes=1024, deepstack=False, device="cpu", http_rvq=False
    )
    plane = EncodeDataPlane(
        model=Tower(),
        cache=EmbeddingStorage(0, 0, torch.device("cpu")),
        ring=ring,
        device="cpu",
        tp_cpu_group=None,
    )
    plane.admit([(i, msg[2:]) for i, msg in enumerate(messages)])
    assert all(not path.exists() for path in paths)
    plane.encode([(0, 0), (1, 1)])
    assert [(row[1], row[2]) for row in plane.encoded()] == [(None, 128), (None, 256)]
    for slot, request in enumerate(requests):
        expected = request.items[0].feature
        start = slot * ring.slot_bytes
        pixels = ring.buffer[start : start + expected.nbytes].view(torch.float32)
        assert torch.equal(pixels, expected.flatten())
    first, second = [int.from_bytes(msg[1], "little") for msg in messages]

    def ack(engine, *tickets):
        outgoing.send(
            msgspec.msgpack.encode(["EncodeInputsReleasedV1", engine, tickets])
        )

    ack(8, first)
    ack(7, second, second)
    _wait_for_pending(frontend, 1)
    assert frontend.pending_inputs() == (1, sizes[0])
    with pytest.raises(EncoderOverloaded):
        asyncio.run(send())
    submission.withdraw()
    assert incoming.recv_multipart() == [b"\x05", messages[0][1]]
    assert frontend.pending_inputs() == (1, sizes[0])
    ack(7, first)
    _wait_for_pending(frontend, 0)
    assert frontend.pending_inputs() == (0, 0)


@pytest.mark.parametrize("submit", [submit_encode_inputs, submit_shm_encode_inputs])
def test_refusals_do_not_send_a_partial_prompt(encoder, submit):
    frontend, incoming, _ = encoder
    # Raw tensors fit. Headers and auxiliary frames take it over the limit.
    with pytest.raises(EncoderInputTooLarge):
        asyncio.run(submit(frontend, [_request(256), _request(256, 42)]))
    with pytest.raises(EncoderInputTooLarge):
        asyncio.run(submit(frontend, [_request(513)]))
    with pytest.raises(EncoderInputTooLarge):
        asyncio.run(submit(frontend, [_request(1, i) for i in range(3)]))
    with pytest.raises(EngineError, match="distinct rooms"):
        asyncio.run(submit(frontend, [_request(1), _request(1)]))
    assert frontend.pending_inputs() == (0, 0)
    with pytest.raises(EngineError, match="empty encoder request"):
        frontend.try_reserve_inputs([1]).submit([[]])
    assert frontend.pending_inputs() == (0, 0)
    assert not incoming.poll(50)


@pytest.mark.parametrize("submit", [submit_encode_inputs, submit_shm_encode_inputs])
def test_cancel_before_publication(encoder, submit):
    frontend, incoming, _ = encoder
    started, resume = threading.Event(), threading.Event()

    class PausedTensor(torch.Tensor):
        def detach(self):
            started.set()
            assert resume.wait(5)
            return super().detach()

    async def cancel():
        request = _request(10)
        request.items[0].feature = request.items[0].feature.as_subclass(PausedTensor)
        task = asyncio.create_task(submit(frontend, [request]))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert frontend.pending_inputs() == (1, 40)
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel())
    assert frontend.pending_inputs() == (0, 0)
    assert not incoming.poll(50)
