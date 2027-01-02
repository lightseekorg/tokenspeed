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

"""The msgpack ZMQ wire's Python half.

Requests and outputs are the native tagged io_struct types: a request frame
decodes straight into ``TokenizedGenerateReqInput`` and a per-step output is
the slim ``BatchTokenIDOutSlim`` slice. The sockets and the startup handshake
are the Rust side's (``ts-client`` binds as the frontend, ``ts-host`` connects
as the engine); Python encodes what the frontend submits, decodes what an
engine rank hands its data plane, and builds the map-encoded ready response
an engine registers with.
"""

from __future__ import annotations

import functools
import operator

import msgspec

from tokenspeed.runtime.engine.io_struct import (
    AbortReq,
    DemoteCacheGroupsReqInput,
    DemoteCacheGroupsReqOutput,
    DestroyWeightsUpdateGroupReqInput,
    DestroyWeightsUpdateGroupReqOutput,
    FlushCacheReqInput,
    FlushCacheReqOutput,
    GetAdmissionReqInput,
    GetAdmissionReqOutput,
    GetInternalStateReq,
    GetInternalStateReqOutput,
    GetSharedPrefixPublicationReqInput,
    GetSharedPrefixPublicationReqOutput,
    InitWeightsUpdateGroupReqInput,
    InitWeightsUpdateGroupReqOutput,
    IsSchedulerPausedReqInput,
    IsSchedulerPausedReqOutput,
    IsSleepingReqInput,
    IsSleepingReqOutput,
    MsgpackDecoder,
    PauseSchedulerReqInput,
    PauseSchedulerReqOutput,
    ProfileReq,
    ProfileReqOutput,
    RebalanceExpertsReqInput,
    RebalanceExpertsReqOutput,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ReloadForwardReqInput,
    ReloadForwardReqOutput,
    ResumeMemoryOccupationReqInput,
    ResumeMemoryOccupationReqOutput,
    ResumeSchedulerReqInput,
    ResumeSchedulerReqOutput,
    SetInternalStateReq,
    SetInternalStateReqOutput,
    TokenizedGenerateReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromDiskReqOutput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromDistributedReqOutput,
    UpdateWeightsFromMooncakeReqInput,
    UpdateWeightsFromMooncakeReqOutput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightsFromTensorReqOutput,
)
from tokenspeed.runtime.multimodal.mrope_facts import mrope_facts

# Single-byte request-type frame: sent as a raw ZMQ frame ahead of the msgpack
# payload so the receiver can dispatch without decoding first.
REQ_TYPE_ADD = b"\x00"
REQ_TYPE_ABORT = b"\x01"
REQ_TYPE_CONTROL = b"\x02"

# The control operations a CONTROL message carries, as tagged structs, and
# their replies, which share the output socket with the output batches (the
# tag tells them apart). An engine answers each kind of operation in the
# order it received them; the replies carry no request id.
CONTROL_REQUESTS = (
    GetSharedPrefixPublicationReqInput,
    DemoteCacheGroupsReqInput,
    GetAdmissionReqInput,
    FlushCacheReqInput,
    PauseSchedulerReqInput,
    ResumeSchedulerReqInput,
    IsSchedulerPausedReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromTensorReqInput,
    InitWeightsUpdateGroupReqInput,
    DestroyWeightsUpdateGroupReqInput,
    UpdateWeightsFromMooncakeReqInput,
    RebalanceExpertsReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    IsSleepingReqInput,
    GetInternalStateReq,
    SetInternalStateReq,
    ProfileReq,
    ReloadForwardReqInput,
)
CONTROL_OUTPUTS = (
    GetSharedPrefixPublicationReqOutput,
    DemoteCacheGroupsReqOutput,
    GetAdmissionReqOutput,
    FlushCacheReqOutput,
    PauseSchedulerReqOutput,
    ResumeSchedulerReqOutput,
    IsSchedulerPausedReqOutput,
    UpdateWeightFromDiskReqOutput,
    UpdateWeightsFromDistributedReqOutput,
    UpdateWeightsFromTensorReqOutput,
    InitWeightsUpdateGroupReqOutput,
    DestroyWeightsUpdateGroupReqOutput,
    UpdateWeightsFromMooncakeReqOutput,
    RebalanceExpertsReqOutput,
    ReleaseMemoryOccupationReqOutput,
    ResumeMemoryOccupationReqOutput,
    IsSleepingReqOutput,
    GetInternalStateReqOutput,
    SetInternalStateReqOutput,
    ProfileReqOutput,
    ReloadForwardReqOutput,
)


# ----------------------------------------------------------------------------
# The engine's ready response, encoded as a msgpack MAP with named keys
# (msgspec's default struct encoding), matching the frontend's
# `rmp_serde::to_vec_named` codec. Do NOT make it ``array_like``; only the
# request/output data-plane structs are positional tuples.
# ----------------------------------------------------------------------------


class WireEngineCoreReadyResponse(msgspec.Struct):
    """Engine -> frontend post-init config, sent on the input-socket
    registration once the HELLO/INIT/READY handshake completes.

    Field names (not order) are the wire contract for this map-encoded struct.
    """

    max_model_len: int = 0
    num_gpu_blocks: int = 0
    prefix_granularity: int = 0
    dp_stats_address: str | None = None
    dtype: str = "bfloat16"
    multimodal_encoder_dtype: str | None = None
    vllm_version: str = ""
    world_size: int = 1
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    # The frontend's key for KV parallelism (``--kv-parallel-size``); the
    # wire name is the frontend's contract, not this project's vocabulary.
    decode_context_parallel_size: int = 1
    data_parallel_rank: int = 0
    max_num_seqs: int = 0
    max_num_batched_tokens: int = 0
    instance_id: str = ""
    kv_cache_size_tokens: int | None = None
    kv_cache_max_concurrency: float | None = None
    kv_events_config: dict | None = None
    # The request types the engine takes and the field order of the
    # positional structs it decodes and emits; the host fills both
    # (``ts-wire``'s ``declare_scheduler`` / ``declare_encoder``).
    request_types: list[str] = msgspec.field(default_factory=list)
    positional_layouts: dict[str, list[str]] = msgspec.field(default_factory=dict)
    # The engine's role, and where a prefill or encode engine's bootstrap
    # server listens: the rendezvous a frontend puts on its requests.
    disaggregation_mode: str | None = None
    bootstrap_host: str | None = None
    bootstrap_port: int | None = None
    # Checkpoint facts a frontend computes multimodal items' MRoPE positions
    # from (``multimodal/mrope_facts.py``'s ``mrope_facts``).
    model_type: str | None = None
    architectures: list[str] = msgspec.field(default_factory=list)
    mrope_positions: bool | None = None
    spatial_merge_size: int | None = None
    image_token_id: int | None = None
    video_token_id: int | None = None
    # Effective target output vocabulary, after revision/config overrides.
    output_vocab_size: int | None = None
    # The native host advertises support for producer-owned image segments.
    image_shm_claim: bool = False
    # With peer prefix sharing (``--peer-prefix-port``): the name a request's
    # ``peer_holder`` gives this engine, and the hex digest of the cache
    # identity it started with (never re-registered on live weight updates).
    # While both engines serve their startup weights, a prefill or fused
    # engine reads only from an engine whose digest equals its own. Without
    # ``--enable-memory-saver``, a live weight update that keeps
    # ``weight_version`` (``flush_cache=False``, or ``flush_cache=True`` with
    # the same version) leaves the startup identity active so equal startup
    # digests still match across changed weights, while a flushed update that
    # changes ``weight_version`` disables peer admission until restart. Only
    # ``--enable-memory-saver`` installs a new live identity without
    # restarting.
    peer_prefix_endpoint: str | None = None
    peer_prefix_identity: str | None = None


_ENC = msgspec.msgpack.Encoder()
_DEC_ABORT = msgspec.msgpack.Decoder(list[str])
# Native tagged request decode, tensor/aux-frame aware for multimodal payloads.
_DEC_ADD = MsgpackDecoder(TokenizedGenerateReqInput)
# Tagged unions: the tag selects the struct.
_DEC_CONTROL = msgspec.msgpack.Decoder(functools.reduce(operator.or_, CONTROL_REQUESTS))
_DEC_CONTROL_OUTPUT = msgspec.msgpack.Decoder(
    functools.reduce(operator.or_, CONTROL_OUTPUTS)
)


# SMG decodes the ready response's dtype into a fixed enum of these strings, so
# map tokenspeed's dtype onto the nearest one.
_WIRE_DTYPE_MAP = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "half": "float16",
    "fp16": "float16",
    "float32": "float32",
    "float": "float32",
    "fp32": "float32",
}


def wire_dtype(dtype) -> str:
    """Map a tokenspeed/torch dtype onto SMG's wire dtype enum string.

    Args:
        dtype: A torch dtype or its string form (e.g. ``torch.bfloat16``,
            ``"bf16"``).

    Returns:
        The wire enum string (``"bfloat16"`` / ``"float16"`` / ``"float32"``).

    Raises:
        ValueError: for unmapped dtypes — fail at handshake time: misreporting
            the dtype to the frontend is worse than refusing to start.
    """
    key = str(dtype).lower().replace("torch.", "")
    mapped = _WIRE_DTYPE_MAP.get(key)
    if mapped is None:
        raise ValueError(
            f"dtype {dtype!r} has no SMG wire mapping; extend _WIRE_DTYPE_MAP"
        )
    return mapped


def encode(obj: msgspec.Struct) -> bytes:
    """Encode a handshake struct to a msgpack payload."""
    return _ENC.encode(obj)


def encode_control(obj: msgspec.Struct) -> bytes:
    """Encode a control operation or its reply."""
    if not isinstance(obj, CONTROL_REQUESTS + CONTROL_OUTPUTS):
        raise TypeError(f"{type(obj).__name__} is not a control message")
    return _ENC.encode(obj)


def decode_control_output(payload: bytes):
    """Decode a control reply from an engine's output socket."""
    return _DEC_CONTROL_OUTPUT.decode(payload)


def decode_abort(payload: bytes) -> list[str]:
    """Decode an ABORT payload (a msgpack array of request ids)."""
    return _DEC_ABORT.decode(payload)


def _finalize_generate_request(io: TokenizedGenerateReqInput) -> None:
    """Run the request-materialization steps the frontend's input processor
    performs for in-process requests, which this wire bypasses.

    ``resolve_seed`` derives a None seed deterministically from the rid so all
    TP/DP ranks agree on it; ``normalize`` fills the scheduler-required
    defaults (e.g. stop_strs). The frontend sends token ids and stop_token_ids
    (never stop strings), so no tokenizer is needed. ``verify(vocab_size)``
    is also part of that pipeline, but it needs vocab_size, which this pure
    wire layer does not have; the engine's admission checks the vocabulary.
    """
    sampling_params = io.sampling_params
    sampling_params.resolve_seed(io.rid)
    sampling_params.normalize(tokenizer=None)
    # The engine does not multiplex one request into n completions (the
    # frontend fans out n > 1 itself and rejects it on its side). Mark the
    # request instead of raising so it terminates with an abort output
    # rather than being dropped as a malformed frame.
    if sampling_params.n != 1:
        io.validation_error = (
            f"n={sampling_params.n} is not supported on the msgpack "
            "wire; the frontend must fan out n > 1 itself"
        )


def decode_request_frames(frames: list[bytes]) -> list:
    """Decode a ``[type_byte, payload, *aux]`` request into io_structs.

    Returns a list because a single ABORT frame may carry several request ids;
    an ADD always yields exactly one ``TokenizedGenerateReqInput``. ADD aux
    frames hold out-of-band tensor buffers (frame indices are relative to the
    payload, which is buffer 0).
    """
    if len(frames) < 2:
        raise ValueError(
            f"msgpack request needs >=2 frames (type, payload), got {len(frames)}"
        )
    type_byte = frames[0]
    if type_byte == REQ_TYPE_ADD:
        io = _DEC_ADD.decode(frames[1:])
        _finalize_generate_request(io)
        return [io]
    if type_byte == REQ_TYPE_ABORT:
        return [AbortReq(rid=rid) for rid in decode_abort(frames[1])]
    if type_byte == REQ_TYPE_CONTROL:
        return [_DEC_CONTROL.decode(frames[1])]
    raise ValueError(f"unknown msgpack request type byte: {type_byte!r}")


def _tokenspeed_version() -> str:
    try:
        from tokenspeed.version import __version__

        return __version__
    except Exception:
        return "unknown"


def _model_facts(hf_config) -> dict:
    """The ready response's checkpoint facts: what a frontend reads to
    compute multimodal items' MRoPE positions."""
    return {
        "model_type": getattr(hf_config, "model_type", None),
        "architectures": list(getattr(hf_config, "architectures", None) or []),
        **mrope_facts(hf_config),
    }


def engine_ready_response(
    *,
    server_args,
    model_config,
    geometry,
    multimodal_encoder_dtype,
    world_size: int,
    dp_size: int,
    attn_tp_size: int,
    dp_rank: int,
    kv_cache_size_tokens: int,
    bootstrap: tuple[str, int] | None,
    peer: tuple[str, bytes] | None,
) -> WireEngineCoreReadyResponse:
    """The ready response an engine rank registers with. The host declares
    the request types and positional layouts on top.

    Args:
        server_args: The resolved server arguments.
        model_config: The target model's config.
        geometry: The scheduler's cache geometry.
        multimodal_encoder_dtype: The vision tower's dtype, or None.
        world_size: Ranks in the engine.
        dp_size: Attention-DP ranks.
        attn_tp_size: Attention-TP ranks.
        dp_rank: This rank's attention-DP rank.
        kv_cache_size_tokens: The tokens the cache admits.
        bootstrap: A prefill engine's KV bootstrap server, ``(host, port)``;
            None for the other roles.
        peer: This rank's peer prefix endpoint, ``(name, cache identity)``;
            None without peer prefix sharing.
    """
    host, port = bootstrap if bootstrap is not None else (None, None)
    peer_name, peer_identity = peer if peer is not None else (None, None)
    # The frontend keeps at most request_window requests on this engine group.
    # A decode engine's extra slots, per attention-DP rank, also hold requests
    # whose KV is still landing, so its window includes them.
    request_window = server_args.max_num_seqs
    if server_args.disaggregation_mode == "decode":
        request_window += server_args.disaggregation_decode_extra_slots * dp_size
    return WireEngineCoreReadyResponse(
        max_model_len=model_config.context_len,
        output_vocab_size=model_config.vocab_size,
        num_gpu_blocks=geometry.num_device_pages,
        prefix_granularity=geometry.prefix_granularity,
        dtype=wire_dtype(model_config.dtype),
        multimodal_encoder_dtype=multimodal_encoder_dtype,
        vllm_version=f"tokenspeed-{_tokenspeed_version()}",
        world_size=world_size,
        data_parallel_size=dp_size,
        tensor_parallel_size=attn_tp_size,
        decode_context_parallel_size=server_args.kv_parallel_size,
        data_parallel_rank=dp_rank,
        max_num_seqs=request_window,
        # chunked_prefill_size=-1 means "disabled"; the wire field is a
        # non-negative integer for the frontend, so clamp to 0 (= no cap).
        max_num_batched_tokens=max(0, server_args.chunked_prefill_size),
        instance_id=server_args.served_model_name or server_args.model,
        kv_cache_size_tokens=kv_cache_size_tokens,
        disaggregation_mode=server_args.disaggregation_mode,
        bootstrap_host=host,
        bootstrap_port=port,
        peer_prefix_endpoint=peer_name,
        peer_prefix_identity=(
            peer_identity.hex() if peer_identity is not None else None
        ),
        **_model_facts(model_config.hf_config),
    )


def encode_ready_response(
    *, server_args, hf_config, dtype, bootstrap: tuple[str, int]
) -> WireEngineCoreReadyResponse:
    """The ready response an EPD encode server's first rank registers with:
    no scheduler, no KV cache. The host declares it an encoder.

    Args:
        server_args: The resolved server arguments.
        hf_config: The checkpoint's config.
        dtype: The vision tower's dtype.
        bootstrap: The encode server's bootstrap server, ``(host, port)``,
            which the prefill ranks ask for their embeddings.
    """
    host, port = bootstrap
    return WireEngineCoreReadyResponse(
        dtype=wire_dtype(dtype),
        multimodal_encoder_dtype=wire_dtype(dtype),
        vllm_version=f"tokenspeed-{_tokenspeed_version()}",
        instance_id=server_args.served_model_name or server_args.model,
        disaggregation_mode="encode",
        bootstrap_host=host,
        bootstrap_port=port,
        **_model_facts(hf_config),
    )
