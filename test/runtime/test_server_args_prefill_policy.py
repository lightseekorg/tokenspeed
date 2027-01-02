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

import dataclasses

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


def test_early_prefill_window_defaults_off_and_parses_cli_flags():
    args = ServerArgs(model="x")
    assert args.prefill_delay is None
    assert (args.prefill_delay_min_tokens, args.prefill_delay_release_window) == (0, 0)
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--data-parallel-size",
            "2",
            "--prefill-attempt-interval",
            "4",
            "--prefill-any-attempt-interval",
            "8",
            "--prefill-delay-min-tokens",
            "512",
            "--prefill-delay-release-window",
            "6",
        ]
    )
    assert args.prefill_delay == (4, 8, False)
    assert (args.prefill_delay_min_tokens, args.prefill_delay_release_window) == (
        512,
        6,
    )


def test_early_prefill_window_fields_do_not_shift_positional_server_args():
    defaults = ServerArgs(model="x")
    values = dataclasses.asdict(defaults)
    positional_fields = tuple(
        field
        for field in dataclasses.fields(ServerArgs)
        if field.init and not field.kw_only
    )
    prefill_single_round = next(
        index
        for index, field in enumerate(positional_fields)
        if field.name == "prefill_single_round"
    )
    positional_values = [
        values[field.name] for field in positional_fields[: prefill_single_round + 1]
    ]
    reconstructed = ServerArgs(*positional_values, True, 3)
    assert reconstructed.enable_state_checkpoint_in_forward is True
    assert reconstructed.checkpoint_retention_requests == 3
    assert reconstructed.prefill_delay_min_tokens == 0
    assert reconstructed.prefill_delay_release_window == 0


@pytest.mark.parametrize(
    "minimum,window,dp,gate,message",
    [
        (512, 0, 2, False, "requires --prefill-attempt-interval"),
        (512, 0, 1, True, "requires attention DP"),
        (0, 1, 2, True, "requires --prefill-delay-min-tokens"),
        (1, 0, 2, True, "requires --prefill-delay-min-tokens"),
        (2**31, 0, 2, True, r"smaller than 2\*\*31"),
        (512, 8, 2, True, "smaller than the ANY interval"),
        (512, -1, 2, True, "non-negative"),
        (-1, 0, 2, True, "non-negative"),
    ],
)
def test_early_prefill_window_rejects_ineffective_settings(
    minimum, window, dp, gate, message
):
    with pytest.raises(ValueError, match=message):
        ServerArgs(
            model="x",
            data_parallel_size=dp,
            prefill_attempt_interval=4 if gate else None,
            prefill_any_attempt_interval=8 if gate else None,
            prefill_delay_min_tokens=minimum,
            prefill_delay_release_window=window,
        )


def test_early_prefill_window_requires_a_dp_coordination_group_or_kvstore_backend():
    with pytest.raises(
        ValueError,
        match="TP or EP group spanning multiple ranks, or --kvstore-storage-backend",
    ):
        ServerArgs(
            model="x",
            data_parallel_size=2,
            moe_tp_size=1,
            ep_size=1,
            prefill_attempt_interval=4,
            prefill_any_attempt_interval=8,
            prefill_delay_min_tokens=18,
        )

    args = ServerArgs(
        model="x",
        data_parallel_size=2,
        moe_tp_size=1,
        ep_size=1,
        kvstore_storage_backend="memory",
        prefill_attempt_interval=4,
        prefill_any_attempt_interval=8,
        prefill_delay_min_tokens=18,
    )
    args.validate_prefill_delay()
