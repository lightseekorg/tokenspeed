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


@pytest.mark.parametrize("tokens,grace", [(0, 0), (512, 0), (512, 6)])
def test_prefill_delay_peer_options_match_legacy_launches(tokens, grace):
    flags = [
        "--model",
        "x",
        "--prefill-attempt-interval",
        "4",
        "--prefill-any-attempt-interval",
        "8",
    ]
    gate = dict(model="x", prefill_attempt_interval=4, prefill_any_attempt_interval=8)
    for prefix in ("prefill-delay-peer", "peer-prefill"):
        cli = prepare_server_args(
            [
                *flags,
                f"--{prefix}-max-tokens",
                str(tokens),
                f"--{prefix}-grace-rounds",
                str(grace),
            ]
        )
        key = prefix.replace("-", "_")
        direct = ServerArgs(
            **gate, **{f"{key}_max_tokens": tokens, f"{key}_grace_rounds": grace}
        )
        for args in (cli, direct):
            assert args.prefill_delay == (4, 8, False)
            assert args.prefill_delay_window == (tokens, grace)


def test_prefill_delay_window_requires_no_new_dependency():
    args = ServerArgs(
        model="x", prefill_delay_peer_max_tokens=512, prefill_delay_peer_grace_rounds=6
    )
    assert args.prefill_delay is None
    args.prefill_attempt_interval = 4
    args.prefill_any_attempt_interval = 8
    assert args.prefill_delay_window == (512, 6)
    args.prefill_delay_peer_grace_rounds = 8
    with pytest.raises(ValueError, match="smaller than the ANY interval"):
        _ = args.prefill_delay
    args.prefill_delay_peer_grace_rounds = -1
    with pytest.raises(ValueError, match="non-negative"):
        _ = args.prefill_delay


def test_prefill_delay_window_rejects_conflicting_aliases():
    with pytest.raises(ValueError, match="conflict"):
        ServerArgs(
            model="x", prefill_delay_peer_max_tokens=0, peer_prefill_max_tokens=512
        )
    with pytest.raises(ValueError, match="conflict"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--prefill-delay-peer-grace-rounds",
                "2",
                "--peer-prefill-grace-rounds",
                "6",
            ]
        )


def test_prefill_delay_help_groups_gate_and_window_options(capsys):
    with pytest.raises(SystemExit) as result:
        prepare_server_args(["--help"])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    group = help_text.split("\nPrefill Delay:\n", 1)[1]
    assert "--prefill-attempt-interval" in group
    assert "--prefill-any-attempt-interval" in group
    assert "--prefill-single-round" in group
    assert "--prefill-delay-min-tokens" in group
    assert "--prefill-delay-release-window" in group
    assert "--prefill-delay-peer-" not in help_text
    assert "--peer-prefill-" not in help_text


@pytest.mark.parametrize("minimum,limit", [(0, 0), (1, 0), (512, 511), (513, 512)])
def test_short_prefill_threshold_is_exclusive_without_peer_support(minimum, limit):
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--prefill-attempt-interval",
            "4",
            "--prefill-any-attempt-interval",
            "8",
            "--prefill-delay-min-tokens",
            str(minimum),
            "--prefill-delay-release-window",
            "6",
        ]
    )
    assert args.peer_prefix_port is None
    assert args.prefill_delay == (4, 8, False)
    assert args.prefill_delay_window == (limit, 6)


def test_short_prefill_release_window_does_not_enable_delay_or_peer_sharing():
    args = ServerArgs(
        model="x", prefill_delay_min_tokens=512, prefill_delay_release_window=6
    )
    assert args.prefill_delay is None
    assert args.peer_prefix_port is None
    args.prefill_attempt_interval = 4
    args.prefill_any_attempt_interval = 8
    assert args.prefill_delay_window == (511, 6)
    args.prefill_delay_release_window = 8
    with pytest.raises(ValueError, match="smaller than the ANY interval"):
        _ = args.prefill_delay
    args.prefill_delay_release_window = 0
    assert args.prefill_delay_window == (511, 0)
    args.prefill_delay_min_tokens = -1
    with pytest.raises(ValueError, match="non-negative"):
        _ = args.prefill_delay


def test_legacy_peer_settings_do_not_enable_ordinary_short_prefills():
    args = ServerArgs(
        model="x", peer_prefill_max_tokens=512, peer_prefill_grace_rounds=6
    )
    assert args.prefill_delay_min_tokens == 0
    assert args.prefill_delay_window == (512, 6)
    args.prefill_delay_min_tokens = 512
    with pytest.raises(ValueError, match="conflicts"):
        _ = args.prefill_delay
