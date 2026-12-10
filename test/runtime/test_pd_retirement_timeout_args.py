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

"""Decode configuration for the CancelAck waiting period."""

import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402


class DecodeArgs(ServerArgs):
    """Resolve the PD configuration without loading a model or allocating a device."""

    def __post_init__(self):
        self.mapping = Mapping()
        self.resolve_disaggregation()


def parse_args(argv):
    parser = argparse.ArgumentParser()
    DecodeArgs.add_cli_args(parser)
    return DecodeArgs.from_cli_args(parser.parse_args(argv))


@pytest.mark.parametrize("role", ["null", "prefill", "decode", "encode"])
def test_omitted_timeout_selects_the_native_default(role):
    args = DecodeArgs(model="unused", disaggregation_mode=role)
    assert args.disaggregation_retirement_timeout is None
    assert args.disaggregation_unsafe_retirement_on_timeout is False


@pytest.mark.parametrize("role", ["null", "prefill", "encode"])
def test_non_decode_refuses_retirement_timeout(role):
    with pytest.raises(ValueError, match="requires --disaggregation-mode decode"):
        DecodeArgs(
            model="unused",
            disaggregation_mode=role,
            disaggregation_retirement_timeout=30,
        )


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_retirement_timeout_must_be_finite_and_positive(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        DecodeArgs(
            model="unused",
            disaggregation_mode="decode",
            disaggregation_retirement_timeout=timeout,
        )


def test_cli_preserves_explicit_retirement_deadline():
    args = parse_args(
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


@pytest.mark.parametrize(
    "legacy_timeout_args", [[], ["--disaggregation-retirement-timeout", "12.5"]]
)
def test_deprecated_flag_preserves_the_explicit_ack_timeout(legacy_timeout_args):
    args = parse_args(
        [
            "--model",
            "unused",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-unsafe-retirement-on-timeout",
            *legacy_timeout_args,
        ]
    )
    assert args.disaggregation_retirement_timeout == (
        12.5 if legacy_timeout_args else None
    )
