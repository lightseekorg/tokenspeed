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


"""``--enable-startup-requests`` defaults on for the checkpoints whose request
bookkeeping and helper kernels would otherwise compile on the first client
request, where the configuration supports it."""

from __future__ import annotations

import json

import pytest

from tokenspeed.runtime.utils.server_args import (
    STARTUP_REQUESTS_ARCHITECTURES,
    ServerArgs,
)


def _checkpoint(tmp_path, architecture: str) -> str:
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    return str(tmp_path)


QWEN4 = "Qwen4MoeForConditionalGeneration"


@pytest.mark.parametrize(
    ("architecture", "kwargs", "expected"),
    [
        *[(a, {}, True) for a in STARTUP_REQUESTS_ARCHITECTURES],
        ("LlamaForCausalLM", {}, False),
        (QWEN4, {"enable_startup_requests": False}, False),
        # The default yields to what startup requests do not support.
        (QWEN4, {"kvstore_storage_backend": "file"}, False),
    ],
)
def test_startup_requests_default(tmp_path, architecture, kwargs, expected):
    args = ServerArgs(model=_checkpoint(tmp_path, architecture), **kwargs)
    assert args.enable_startup_requests is expected


def test_an_explicit_request_for_an_unsupported_setup_is_refused(tmp_path):
    with pytest.raises(
        ValueError, match="not supported with --kvstore-storage-backend"
    ):
        ServerArgs(
            model=_checkpoint(tmp_path, QWEN4),
            enable_startup_requests=True,
            kvstore_storage_backend="file",
        )
