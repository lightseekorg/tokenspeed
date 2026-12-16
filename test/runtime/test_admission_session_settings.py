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

import msgspec
import pytest

from tokenspeed.runtime.pd.admission_sessions import AdmissionSessionSettings


def test_explicit_session_settings_roundtrip(tmp_path):
    path = tmp_path / "sessions.json"
    values = dict(
        version=1,
        max_admission_sessions=128,
        max_admission_session_bytes=4096,
        request_timeout_ms=20000,
    )
    path.write_text(json.dumps(values))
    settings = AdmissionSessionSettings.load(str(path))
    assert settings.native_bounds() == (128, 4096, 20000)


@pytest.mark.parametrize(
    "field",
    [
        "version",
        "max_admission_sessions",
        "max_admission_session_bytes",
        "request_timeout_ms",
    ],
)
def test_session_settings_reject_missing_limits(tmp_path, field):
    values = dict(
        version=1,
        max_admission_sessions=128,
        max_admission_session_bytes=4096,
        request_timeout_ms=20000,
    )
    del values[field]
    path = tmp_path / "sessions.json"
    path.write_text(json.dumps(values))
    with pytest.raises(msgspec.ValidationError):
        AdmissionSessionSettings.load(str(path))


@pytest.mark.parametrize(
    "values",
    [
        dict(version=2),
        dict(max_admission_sessions=0),
        dict(max_admission_session_bytes=0),
        dict(request_timeout_ms=0),
        dict(request_timeout_ms=2**31),
        dict(max_admission_session_bytes=2**63),
        dict(unknown_limit=1),
    ],
)
def test_session_settings_reject_invalid_bounds(tmp_path, values):
    config = dict(
        version=1,
        max_admission_sessions=128,
        max_admission_session_bytes=4096,
        request_timeout_ms=20000,
    )
    path = tmp_path / "sessions.json"
    path.write_text(json.dumps(config | values))
    with pytest.raises((ValueError, msgspec.ValidationError)):
        AdmissionSessionSettings.load(str(path))


def ready_settings():
    from tokenspeed.runtime.pd.decode_ready import ReadySettings

    return ReadySettings(
        instance_id="d",
        compatibility_id="model",
        peers=(("d", 42001),),
        local_peers=(("d", 42001),),
        local_preference_ms=0,
        execution_slots=4,
        resident_slots=8,
        idle_timeout_s=100,
        max_transfer_bytes=4096,
        max_write_tasks=1,
        max_pending_requests=8,
        max_pending_bytes=4096,
        max_admission_sessions=128,
        max_admission_session_bytes=4096,
        request_timeout_ms=20000,
        max_output_messages=8,
    )


def test_ordinary_session_support_is_explicitly_disabled_without_config():
    from tokenspeed.runtime.pd.admission_sessions import session_settings

    assert session_settings(None, None) is None


def test_decode_inherits_its_original_explicit_session_bounds():
    from tokenspeed.runtime.pd.admission_sessions import session_settings

    assert session_settings(None, ready_settings()).native_bounds() == (
        128,
        4096,
        20000,
    )


def test_explicit_prefill_and_matching_decode_config_keep_the_same_bounds(tmp_path):
    from tokenspeed.runtime.pd.admission_sessions import session_settings

    path = tmp_path / "sessions.json"
    path.write_text(
        json.dumps(
            dict(
                version=1,
                max_admission_sessions=128,
                max_admission_session_bytes=4096,
                request_timeout_ms=20000,
            )
        )
    )
    explicit = session_settings(str(path), None)
    assert explicit.native_bounds() == (128, 4096, 20000)
    assert session_settings(str(path), ready_settings()) == explicit


def test_an_explicit_conflicting_decode_config_is_never_discarded(tmp_path):
    from tokenspeed.runtime.pd.admission_sessions import session_settings

    path = tmp_path / "sessions.json"
    path.write_text(
        json.dumps(
            dict(
                version=1,
                max_admission_sessions=129,
                max_admission_session_bytes=4096,
                request_timeout_ms=20000,
            )
        )
    )
    with pytest.raises(ValueError, match="disagree"):
        session_settings(str(path), ready_settings())
