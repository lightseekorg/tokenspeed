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

"""Decode configuration for stopping the engine and reusing KV on timeout."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.utils.server_args import (  # noqa: E402
    ServerArgs,
    prepare_server_args,
)


@pytest.mark.parametrize("role", ["null", "prefill", "decode", "encode"])
def test_default_preserves_unbounded_retirement(role):
    args = ServerArgs(model="unused", disaggregation_mode=role)
    assert args.disaggregation_retirement_timeout is None
    assert args.disaggregation_unsafe_retirement_on_timeout is False


@pytest.mark.parametrize("role", ["null", "prefill", "encode"])
def test_non_decode_refuses_retirement_timeout(role):
    with pytest.raises(ValueError, match="requires --disaggregation-mode decode"):
        ServerArgs(
            model="unused",
            disaggregation_mode=role,
            disaggregation_retirement_timeout=30,
        )


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_retirement_timeout_must_be_finite_and_positive(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        ServerArgs(
            model="unused",
            disaggregation_mode="decode",
            disaggregation_retirement_timeout=timeout,
        )


def test_cli_preserves_explicit_retirement_deadline():
    args = prepare_server_args(
        [
            "--model",
            "unused",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-retirement-timeout",
            "12.5",
        ]
    )
    assert args.disaggregation_retirement_timeout == 12.5
    assert args.disaggregation_unsafe_retirement_on_timeout is False


@pytest.mark.parametrize("role", ["null", "prefill", "encode"])
def test_unsafe_retirement_requires_decode(role):
    with pytest.raises(ValueError, match="requires --disaggregation-mode decode"):
        ServerArgs(
            model="unused",
            disaggregation_mode=role,
            disaggregation_unsafe_retirement_on_timeout=True,
        )


def test_unsafe_retirement_rejects_truthy_strings():
    with pytest.raises(ValueError, match="must be a boolean"):
        ServerArgs(
            model="unused",
            disaggregation_mode="decode",
            disaggregation_retirement_timeout=30,
            disaggregation_unsafe_retirement_on_timeout="false",
        )


@pytest.mark.parametrize(
    "legacy_timeout_args", [[], ["--disaggregation-retirement-timeout", "12.5"]]
)
def test_cli_opts_into_unsafe_retirement_at_the_receive_deadline(legacy_timeout_args):
    args = prepare_server_args(
        [
            "--model",
            "unused",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-unsafe-retirement-on-timeout",
            *legacy_timeout_args,
        ]
    )
    assert args.disaggregation_unsafe_retirement_on_timeout is True
