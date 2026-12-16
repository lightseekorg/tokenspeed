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

"""The Python side of the msgpack ZMQ wire (``zmq_wire``): the codec the
data plane decodes requests with and the frontend encodes them with.

Pure CPU: native tagged request structs, map-encoded handshake structs and
request-type dispatch. The engine side's codec is ``ts-wire``, checked
against these structs by its conformance fixtures.
"""

from __future__ import annotations

from types import SimpleNamespace

import msgspec
import pytest
from transformers import PretrainedConfig

from tokenspeed.runtime.engine import zmq_wire
from tokenspeed.runtime.engine.io_struct import (
    AbortReq,
    AdmissionReply,
    MsgpackDecoder,
    MsgpackEncoder,
    TokenizedGenerateReqInput,
    TryAddReqInput,
)
from tokenspeed.runtime.engine.scheduler_utils import SchedulerCacheGeometry
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.utils.server_args import ServerArgs

_ENCODER = MsgpackEncoder()


def _make_request(rid: str = "r1", **overrides) -> TokenizedGenerateReqInput:
    fields = dict(
        rid=rid,
        input_ids=[1, 2, 3],
        sampling_params=SamplingParams(),
        stream=True,
    )
    fields.update(overrides)
    return TokenizedGenerateReqInput(**fields)


def _encode_payload(obj) -> bytes:
    frames = _ENCODER.encode(obj)
    assert len(frames) == 1, "text requests must not need aux frames"
    return frames[0]


# --------------------------------------------------------------------------
# Codec
# --------------------------------------------------------------------------


def test_generate_request_roundtrip():
    sp = SamplingParams(
        temperature=0.7, max_new_tokens=16, stop_token_ids=[2], seed=1234
    )
    req = _make_request(sampling_params=sp, return_logprob=True)

    [io] = zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_ADD, _encode_payload(req)])
    assert io.rid == "r1"
    assert io.input_ids == [1, 2, 3]
    assert io.return_logprob is True
    assert io.stream is True
    assert io.sampling_params.temperature == pytest.approx(0.7)
    assert io.sampling_params.max_new_tokens == 16
    assert io.sampling_params.stop_token_ids == {2}
    assert io.sampling_params.seed == 1234


@pytest.mark.parametrize("nonce", [None, 7])
def test_atomic_admission_requires_a_string_attempt_identity(nonce):
    raw_request = msgspec.msgpack.decode(_encode_payload(_make_request()))
    malformed = msgspec.msgpack.encode(["TryAddReqInput", nonce, raw_request])
    with pytest.raises(msgspec.ValidationError):
        MsgpackDecoder(TryAddReqInput).decode([malformed])
    malformed_reply = msgspec.msgpack.encode(
        ["AdmissionReply", "r1", 0, nonce, "busy", None]
    )
    with pytest.raises(msgspec.ValidationError):
        MsgpackDecoder(AdmissionReply).decode([malformed_reply])


def test_atomic_admission_rejects_pre_nonce_messages():
    with pytest.raises(msgspec.ValidationError):
        MsgpackDecoder(TryAddReqInput).decode([_encode_payload(_make_request())])
    old_reply = msgspec.msgpack.encode(["AdmissionReply", "r1", 0, "busy", None])
    with pytest.raises(msgspec.ValidationError):
        MsgpackDecoder(AdmissionReply).decode([old_reply])


def test_decode_resolves_seed_and_normalizes():
    # The pickle path's input processor runs resolve_seed + normalize; the
    # msgpack path must do the same after decode. Pin the side effects:
    # a None seed derives deterministically from crc32(rid) (rank-agreement),
    # and normalize fills the scheduler-required stop-string defaults.
    import zlib

    req = _make_request()
    [io] = zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_ADD, _encode_payload(req)])
    assert io.sampling_params.seed == zlib.crc32(b"r1") & 0xFFFFFFFF
    assert io.sampling_params.stop_strs == []
    assert io.sampling_params.stop_str_max_len == 0
    assert io.sampling_params.is_normalized is True


def test_decode_marks_parallel_sampling_for_abort():
    # Belt-and-braces with the frontend, which already rejects n > 1. Marked
    # via validation_error (terminal abort) rather than raised, so a skewed
    # frontend gets a terminated stream instead of a dropped message.
    req = _make_request(sampling_params=SamplingParams(n=2))
    [io] = zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_ADD, _encode_payload(req)])
    assert io.validation_error is not None
    assert "n=2" in io.validation_error


def test_generate_request_is_tagged_positional_tuple():
    """The wire form is ``[tag, fields...]`` — the frontend's codec depends on
    the tag name, the arity, and the field order. Pin all three."""
    req = _make_request(rid="x", input_ids=[9])
    raw = msgspec.msgpack.decode(_encode_payload(req))
    assert isinstance(raw, list)
    assert raw[0] == "TokenizedGenerateReqInput"
    assert len(raw) == 36  # tag plus all fields through admission_session
    assert raw[1] == "x"  # rid
    assert raw[2] is None  # http_worker_ipc
    assert raw[3] is None  # input_text
    assert raw[4] == [9]  # input_ids
    assert isinstance(raw[5], list) and len(raw[5]) == 29  # SamplingParams
    assert raw[6] is False  # return_logprob
    assert raw[10] is True  # stream
    assert raw[34] is None  # optional native retirement receipt
    assert raw[35] is None  # optional ordinary Add session identity


def test_ready_ingress_extends_the_existing_positional_wire():
    req = _make_request(rid="x", input_ids=[9])
    req.data_parallel_rank = 3
    raw = msgspec.msgpack.decode(_encode_payload(req))
    assert raw[24] == 3
    assert raw[25:31] == [None, None, [], None, None, False]
    assert raw[31:] == [None, None, None, None, None]
    req.return_full_vocab_topk = True
    req.ready_generation = 2
    req.ready_deadline_unix_ms = 9000
    req.ready_reply_route = "results/attempt-2"
    req.retirement_nonce = "attempt-2:decode"
    assert msgspec.msgpack.decode(_encode_payload(req))[30:] == [
        True,
        2,
        9000,
        "results/attempt-2",
        "attempt-2:decode",
        None,  # ordinary Add session is independent of D Ready metadata
    ]
    for prefix in (raw[:30], [*raw[:30], True]):
        previous = msgspec.msgpack.encode(prefix)
        [decoded] = zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_ADD, previous])
        assert decoded.data_parallel_rank == 3
        assert decoded.return_full_vocab_topk is (len(prefix) == 31)
        assert decoded.ready_generation is None
        assert decoded.retirement_nonce is None
        assert decoded.admission_session is None


def test_sampling_params_wire_order():
    """SamplingParams rides nested as an UNtagged positional array; its
    declaration order is cross-language wire contract."""
    names = [f.name for f in msgspec.structs.fields(SamplingParams)]
    assert names == [
        "max_new_tokens",
        "stop",
        "stop_token_ids",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "min_new_tokens",
        "json_schema",
        "regex",
        "ebnf",
        "structural_tag",
        "ignore_eos",
        "skip_special_tokens",
        "spaces_between_special_tokens",
        "no_stop_trim",
        "thinking_budget",
        "custom_params",
        "stream_interval",
        "logit_bias",
        "seed",
        "logprobs",
        "n",
        "stop_strs",
        "stop_str_max_len",
        "is_normalized",
    ]


def test_generate_request_prefix_decode():
    """The frontend may omit trailing default fields: an 11-element array
    (tag through ``stream``) must decode with the rest defaulted."""
    sp_wire = msgspec.msgpack.decode(msgspec.msgpack.encode(SamplingParams()))
    raw = msgspec.msgpack.encode(
        [
            "TokenizedGenerateReqInput",
            "p1",  # rid
            None,  # http_worker_ipc
            None,  # input_text
            [5, 6],  # input_ids
            sp_wire,  # sampling_params
            False,  # return_logprob
            -1,  # logprob_start_len
            0,  # top_logprobs_num
            None,  # token_ids_logprob
            True,  # stream
        ]
    )
    [io] = zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_ADD, raw])
    assert io.rid == "p1"
    assert io.input_ids == [5, 6]
    assert io.stream is True
    assert io.multimodal_inputs is None
    assert io.validation_error is None


def test_decode_request_frames_add_and_abort():
    add = zmq_wire.decode_request_frames(
        [zmq_wire.REQ_TYPE_ADD, _encode_payload(_make_request())]
    )
    assert len(add) == 1 and add[0].rid == "r1"

    abort_payload = msgspec.msgpack.encode(["a", "b"])
    aborts = zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_ABORT, abort_payload])
    assert [a.rid for a in aborts] == ["a", "b"]
    assert all(isinstance(a, AbortReq) for a in aborts)


def test_decode_request_frames_rejects_unknown_type():
    with pytest.raises(ValueError):
        zmq_wire.decode_request_frames([b"\x09", b""])


def test_ready_response_is_map_encoded():
    """The ready response uses named-key maps (the frontend decodes named
    fields, not positions)."""
    engine_ready = zmq_wire.WireEngineCoreReadyResponse(
        dtype="float16", multimodal_encoder_dtype="bfloat16"
    )
    raw_engine_ready = msgspec.msgpack.decode(zmq_wire.encode(engine_ready))
    assert raw_engine_ready["dtype"] == "float16"
    assert raw_engine_ready["multimodal_encoder_dtype"] == "bfloat16"


@pytest.mark.parametrize(
    "mode, dp_size, extra_slots, window",
    [
        ("null", 1, None, 2),
        ("prefill", 1, None, 2),
        ("decode", 1, None, 4),
        ("decode", 1, 6, 8),
        ("decode", 2, 6, 14),
    ],
)
def test_a_decode_engines_window_counts_its_extra_slots(
    mode, dp_size, extra_slots, window
):
    """A decode engine's window counts its extra slots.

    A frontend keeps at most max_num_seqs requests on an engine; a decode
    engine's extra slots per attention-DP rank (one rank-local batch by
    default) also take requests whose KV is still landing.
    """
    server_args = ServerArgs(
        model="m",
        disaggregation_mode=mode,
        max_num_seqs=2,
        data_parallel_size=dp_size,
        disaggregation_decode_extra_slots=extra_slots,
        # Rank setup resolves this before constructing the wire response.
        chunked_prefill_size=256,
    )
    mapping = server_args.mapping
    ready = zmq_wire.engine_ready_response(
        server_args=server_args,
        # A real ModelConfig needs the model's files.
        model_config=SimpleNamespace(
            context_len=256,
            vocab_size=128,
            dtype="bfloat16",
            hf_config=PretrainedConfig(),
        ),
        geometry=SchedulerCacheGeometry(
            prefix_granularity=64,
            num_device_pages=16,
            num_usable_pages=16,
            token_capacity=1024,
        ),
        multimodal_encoder_dtype=None,
        world_size=mapping.world_size,
        dp_size=mapping.attn.dp_size,
        attn_tp_size=mapping.attn.tp_size,
        dp_rank=0,
        kv_cache_size_tokens=1024,
        bootstrap=None,
    )
    response = msgspec.msgpack.decode(zmq_wire.encode(ready))
    assert response["max_num_seqs"] == window
    assert response["max_num_batched_tokens"] == 256


def test_an_encode_server_registers_its_role_bootstrap_and_model_facts():
    server_args = ServerArgs(model="m", disaggregation_mode="encode")
    hf_config = PretrainedConfig(
        architectures=["Qwen3_5ForConditionalGeneration"],
        rope_scaling={"mrope_section": [11, 11, 10]},
        vision_config={"spatial_merge_size": 2},
        image_token_id=248056,
        video_token_id=248057,
    )
    ready = zmq_wire.encode_ready_response(
        server_args=server_args,
        hf_config=hf_config,
        dtype="bfloat16",
        bootstrap=("10.0.0.9", 8998),
    )
    raw = msgspec.msgpack.decode(zmq_wire.encode(ready))
    assert raw["disaggregation_mode"] == "encode"
    assert (raw["bootstrap_host"], raw["bootstrap_port"]) == ("10.0.0.9", 8998)
    assert raw["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert raw["mrope_positions"] is True
    assert (raw["spatial_merge_size"], raw["image_token_id"]) == (2, 248056)
    # The host declares the request types and layouts on top.
    assert raw["request_types"] == [] and raw["positional_layouts"] == {}
