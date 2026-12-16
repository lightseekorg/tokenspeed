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

import json
from dataclasses import replace

import msgspec
import pytest

from tokenspeed.runtime.pd.decode_ready import (
    ReadyPool,
    _deployment_peers,
    _RankPolicy,
    _replica_identity,
    control_key,
    prefill_idle_timeout_s,
)


def test_pool_bounds_and_rank_ports(tmp_path):
    path = tmp_path / "pool.json"
    settings = dict(
        version=1,
        control_port=65534,
        peers=[["d1", 42001]],
        max_transfer_bytes=4096,
        max_write_tasks=16,
        max_pending_requests=16,
        max_pending_bytes=8192,
        max_admission_sessions=4096,
        max_admission_session_bytes=1048576,
        request_timeout_ms=5000,
        local_preference_ms=20,
    )
    path.write_text(json.dumps(settings))
    pool = ReadyPool.load(str(path))
    assert pool.transfer_share == 2048
    assert pool.max_output_messages == 64
    path.write_text(json.dumps(settings | {"max_output_messages": 2}))
    assert ReadyPool.load(str(path)).max_output_messages == 2
    path.write_text(json.dumps(settings | {"peers": [["d1", 42001], ["d2", 42002]]}))
    assert ReadyPool.load(str(path)).transfer_share == 1024
    assert pool.port(1) == 65535
    with pytest.raises(ValueError, match="port range"):
        pool.port(2)
    for updates in (
        {"local_preference_ms": -1},
        {"local_preference_ms": 1001},
        {"max_pending_bytes": 0},
        {"max_output_messages": 0},
        {"max_write_tasks": 0},
        {"max_write_tasks": 4097},
        {"pending_requests": 8},
        {"request_timeout_ms": -1},
        {"version": 2},
        {"peers": [["d1", 42001], ["d1", 42001]]},
    ):
        path.write_text(json.dumps(settings | updates))
        with pytest.raises((msgspec.ValidationError, ValueError)):
            ReadyPool.load(str(path))


def test_replica_identities_and_policy_agreement_across_attention_dp():
    pool = ReadyPool(
        1,
        42000,
        (("host", 42000), ("host", 42002)),
        4096,
        16,
        32,
        8192,
        4096,
        1048576,
        5000,
        20,
    )
    first = _RankPolicy(
        0, "a0", "disabled", pool, "greedy", b"key", 100, 4, 8, 0, ("host", 42000)
    )
    second = replace(
        first,
        leader=2,
        rank=2,
        endpoint=("host", 42002),
        identity="b0",
        execution_slots=8,
        resident_slots=16,
    )
    members = [
        first,
        replace(first, identity="a1", rank=1, endpoint=("host", 42001)),
        second,
        replace(second, identity="b1", rank=3, endpoint=("host", 42003)),
    ]
    assert _replica_identity(members, 0) == "a0"
    assert _replica_identity(members, 2) == "b0"
    assert _deployment_peers(members) == (("host", 42000), ("host", 42002))
    # A replica may span hosts; only the leader endpoint identifies its KV owner.
    assert _deployment_peers(
        [replace(members[1], endpoint=("other", 42001)), *members[2:], members[0]]
    ) == (("host", 42002), ("host", 42000))
    with pytest.raises(ValueError, match="one endpoint"):
        _deployment_peers(members[1:])
    with pytest.raises(ValueError, match="distinct"):
        _deployment_peers([members[0], replace(second, endpoint=first.endpoint)])
    for incompatible in (
        replace(second, pool=None),
        replace(second, fingerprint="other"),
        replace(second, key_digest=b"other"),
    ):
        with pytest.raises(ValueError, match="across ranks"):
            _replica_identity([first, incompatible], 0)
    with pytest.raises(ValueError, match="across TP ranks"):
        _replica_identity([*members[:3], replace(second, execution_slots=7)], 0)


def test_pool_secret_and_activity_timeout(monkeypatch):
    monkeypatch.delenv("TOKENSPEED_DECODE_PEER_PREFILL_IDLE_TIMEOUT_S", raising=False)
    assert prefill_idle_timeout_s() == 100
    for invalid in ("", "0", "-2", "1.5", "2147483648"):
        monkeypatch.setenv("TOKENSPEED_DECODE_PEER_PREFILL_IDLE_TIMEOUT_S", invalid)
        with pytest.raises(ValueError, match="positive 32-bit"):
            prefill_idle_timeout_s()
    monkeypatch.setenv("TOKENSPEED_DECODE_PEER_PREFILL_IDLE_TIMEOUT_S", "7")
    assert prefill_idle_timeout_s() == 7
    monkeypatch.setenv("TOKENSPEED_DECODE_READY_CONTROL_KEY", "ab" * 32)
    assert control_key() == bytes([171]) * 32
    for wrong in ("", "ab", "z" * 64):
        monkeypatch.setenv("TOKENSPEED_DECODE_READY_CONTROL_KEY", wrong)
        with pytest.raises(ValueError, match="64 hexadecimal"):
            control_key()


def test_peer_requires_explicit_native_retraction_policy():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    options = dict(
        model="fixture",
        disaggregation_mode="decode",
        decode_consumption="peer",
        decode_ready_config="pool.json",
    )
    with pytest.raises(ValueError, match="decode-retraction-policy disabled"):
        ServerArgs(**options, retraction_snapshot_ratio=0)
    args = ServerArgs(**options, decode_retraction_policy="disabled")
    assert args.retraction_snapshot_ratio == 0
    with pytest.raises(ValueError, match="conflicts"):
        ServerArgs(
            **options,
            decode_retraction_policy="disabled",
            debug_force_retraction_interval=2,
        )


def test_pool_requires_explicit_independent_admission_history_bounds(tmp_path):
    path = tmp_path / "pool.json"
    settings = dict(
        version=1,
        control_port=42000,
        peers=[["d1", 42000]],
        max_transfer_bytes=4096,
        max_write_tasks=16,
        max_pending_requests=16,
        max_pending_bytes=8192,
        max_admission_sessions=4096,
        max_admission_session_bytes=1048576,
        request_timeout_ms=5000,
        local_preference_ms=20,
    )
    path.write_text(json.dumps(settings))
    pool = ReadyPool.load(str(path))
    assert pool.max_admission_sessions == 4096
    assert pool.max_admission_session_bytes == 1048576
    for key in ("max_admission_sessions", "max_admission_session_bytes"):
        for value in (None, 0, -1):
            invalid = dict(settings)
            if value is None:
                del invalid[key]
            else:
                invalid[key] = value
            path.write_text(json.dumps(invalid))
            with pytest.raises(msgspec.ValidationError):
                ReadyPool.load(str(path))
