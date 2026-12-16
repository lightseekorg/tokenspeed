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

"""Explicit CPU history bounds for native request admission sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import msgspec

from tokenspeed.runtime.pd.decode_ready import ReadySettings

Limit = Annotated[int, msgspec.Meta(ge=1, le=2**31 - 1)]
ByteLimit = Annotated[int, msgspec.Meta(ge=1, le=2**63 - 1)]


class AdmissionSessionSettings(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    version: int
    max_admission_sessions: Limit
    max_admission_session_bytes: ByteLimit
    request_timeout_ms: Limit

    @classmethod
    def load(cls, path: str) -> AdmissionSessionSettings:
        settings = msgspec.json.decode(Path(path).read_bytes(), type=cls)
        if settings.version != 1:
            raise ValueError(
                f"unknown admission session config version {settings.version}"
            )
        return settings

    def native_bounds(self) -> tuple[int, int, int]:
        """Return explicit identity count, payload bytes, and lifetime milliseconds."""
        return (
            self.max_admission_sessions,
            self.max_admission_session_bytes,
            self.request_timeout_ms,
        )


def session_settings(
    path: str | None, ready: ReadySettings | None
) -> AdmissionSessionSettings | None:
    """Resolve ordinary P opt-in or reuse the exact negotiated D Ready bounds."""
    explicit = AdmissionSessionSettings.load(path) if path is not None else None
    if ready is None:
        return explicit
    inherited = AdmissionSessionSettings(
        version=1,
        max_admission_sessions=ready.max_admission_sessions,
        max_admission_session_bytes=ready.max_admission_session_bytes,
        request_timeout_ms=ready.request_timeout_ms,
    )
    if explicit is not None and explicit != inherited:
        raise ValueError("admission session bounds disagree with Decode Ready settings")
    return inherited
