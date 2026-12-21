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

"""The explicit prefill scheduling policy selector and its compatibility entry point."""

import pytest

from tokenspeed.runtime.utils.server_args import ServerArgs, prepare_server_args


@pytest.mark.parametrize("policy", ["fifo", "short-prefill-first"])
def test_prefill_scheduling_policy_is_preserved_from_cli_and_programmatic_args(policy):
    cli_args = prepare_server_args(
        ["--model", "x", "--prefill-scheduling-policy", policy]
    )
    direct_args = ServerArgs(model="x", prefill_scheduling_policy=policy)
    assert (
        cli_args.prefill_scheduling_policy
        == direct_args.prefill_scheduling_policy
        == policy
    )
    assert not cli_args.enable_short_prefill_first
    assert not direct_args.enable_short_prefill_first


@pytest.mark.parametrize("enabled", [False, True])
def test_omitted_prefill_scheduling_policy_keeps_the_legacy_selector(enabled):
    flags = ["--enable-short-prefill-first"] if enabled else []
    args = prepare_server_args(["--model", "x", *flags])
    assert args.prefill_scheduling_policy is None
    assert args.enable_short_prefill_first is enabled


@pytest.mark.parametrize("policy", ["fifo", "short-prefill-first"])
def test_prefill_scheduling_policy_and_legacy_flag_are_rejected_together(policy):
    with pytest.raises(
        ValueError, match="--prefill-scheduling-policy.*--enable-short-prefill-first"
    ):
        prepare_server_args(
            [
                "--model",
                "x",
                "--prefill-scheduling-policy",
                policy,
                "--enable-short-prefill-first",
            ]
        )
    with pytest.raises(
        ValueError, match="--prefill-scheduling-policy.*--enable-short-prefill-first"
    ):
        ServerArgs(
            model="x", prefill_scheduling_policy=policy, enable_short_prefill_first=True
        )


@pytest.mark.parametrize(
    "policy", ["unknown", "fair-share", "FIFO", "ShortPrefillFirst", "round_robin"]
)
def test_prefill_scheduling_policy_rejects_an_unsupported_selection(policy):
    with pytest.raises(ValueError, match="--prefill-scheduling-policy"):
        ServerArgs(model="x", prefill_scheduling_policy=policy)
    with pytest.raises(SystemExit):
        prepare_server_args(["--model", "x", "--prefill-scheduling-policy", policy])


def test_prefill_scheduling_policy_revalidates_after_configuration_changes():
    args = ServerArgs(model="x", enable_short_prefill_first=True)
    args.prefill_scheduling_policy = "fifo"
    with pytest.raises(
        ValueError, match="--prefill-scheduling-policy.*--enable-short-prefill-first"
    ):
        args.validate()


@pytest.mark.parametrize("policy", ["fifo", "short-prefill-first"])
def test_prefill_scheduling_policy_preserves_the_legacy_chunk_yield(policy):
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--disaggregation-mode",
            "prefill",
            "--chunked-prefill-size",
            "64",
            "--prefill-scheduling-policy",
            policy,
            "--prefill-chunk-yield-tokens",
            "16",
        ]
    )
    assert args.prefill_scheduling_policy == policy
    assert args.prefill_chunk_yield_tokens == 16


@pytest.mark.parametrize("policy", ["fifo", "short-prefill-first", "round_robin"])
def test_engine_rejects_the_gateway_prefill_policy_flag(policy, capsys):
    with pytest.raises(SystemExit) as error:
        prepare_server_args(["--model", "x", "--prefill-policy", policy])
    assert error.value.code == 2
    assert "unrecognized arguments: --prefill-policy" in capsys.readouterr().err


def test_peer_prefill_windows_are_opt_in_and_do_not_enable_delay():
    args = ServerArgs(model="x", max_num_seqs=8)
    assert args.peer_prefill_max_tokens == 0
    assert args.peer_prefill_grace_rounds == 0
    args.peer_prefill_max_tokens = 512
    assert args.prefill_delay is None
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--max-num-seqs",
            "8",
            "--prefill-attempt-interval",
            "4",
            "--prefill-any-attempt-interval",
            "8",
            "--peer-prefill-max-tokens",
            "512",
            "--peer-prefill-grace-rounds",
            "2",
        ]
    )
    assert args.prefill_delay == (4, 8, False)
    assert (args.peer_prefill_max_tokens, args.peer_prefill_grace_rounds) == (512, 2)
    args.peer_prefill_grace_rounds = 8
    with pytest.raises(ValueError, match="smaller than the ANY interval"):
        _ = args.prefill_delay
    args.peer_prefill_max_tokens = -1
    with pytest.raises(ValueError, match="non-negative"):
        _ = args.prefill_delay
