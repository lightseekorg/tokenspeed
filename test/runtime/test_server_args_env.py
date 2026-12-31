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

import pytest

from tokenspeed.runtime.utils.env import (
    global_server_args_dict,
    global_server_args_dict_update,
)
from tokenspeed.runtime.utils.server_args import ServerArgs, prepare_server_args


def test_head_tp_exchange_max_rows_reaches_model_initialization():
    original = global_server_args_dict.copy()
    try:
        args = prepare_server_args(
            [
                "--model",
                "x",
                "--head-tp-exchange-max-rows",
                "128",
            ]
        )
        global_server_args_dict_update(args)
        assert global_server_args_dict["head_tp_exchange_max_rows"] == 128
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


@pytest.mark.parametrize(
    "roles", [("prefill", "decode", "null"), ("decode", "prefill", "null")]
)
def test_resolved_worker_role_reaches_model_initialization(roles):
    original = global_server_args_dict.copy()
    try:
        for role in roles:
            args = prepare_server_args(["--model", "x", "--disaggregation-mode", role])
            global_server_args_dict_update(args)
            assert global_server_args_dict["disaggregation_mode"] == role
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


@pytest.mark.parametrize("enabled", [False, True])
def test_layerwise_prefill_graph_is_opt_in_on_the_layerwise_prefill_role(enabled):
    argv = ["--model", "x", "--disaggregation-mode", "prefill"]
    if enabled:
        argv.append("--enable-layerwise-prefill-graph")
    args = prepare_server_args(argv)
    # The prefill role streams KV layerwise by default.
    assert args.streams_kv_layerwise
    assert args.replays_layerwise_prefill_graphs is enabled


@pytest.mark.parametrize(
    "role_args",
    [
        ["--disaggregation-mode", "null"],
        ["--disaggregation-mode", "decode"],
        [
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-layerwise-interval",
            "0",
        ],
    ],
)
def test_layerwise_prefill_graph_is_refused_where_no_layerwise_prefill_runs(
    role_args,
):
    with pytest.raises(ValueError, match="--enable-layerwise-prefill-graph requires"):
        prepare_server_args(
            ["--model", "x", "--enable-layerwise-prefill-graph", *role_args]
        )


def test_prefill_kv_limit_reaches_model_initialization_and_can_be_disabled():
    original = global_server_args_dict.copy()
    try:
        for limit in (32768, None, 65536, None):
            argv = ["--model", "x", "--max-model-len", "16384"]
            if limit is not None:
                argv += ["--chunk-prefill-kv-size", str(limit)]
            global_server_args_dict_update(prepare_server_args(argv))
            assert global_server_args_dict["chunk_prefill_kv_size"] == limit
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


@pytest.mark.parametrize(
    "options",
    [
        ["--ttft-trace-sampling-percentage", "1"],
        ["--ttft-trace-sampling-percentage=1"],
    ],
)
def test_removed_pd_ttft_sampling_argument_is_rejected(capsys, options):
    with pytest.raises(SystemExit) as error:
        prepare_server_args(["--model", "x", *options])
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "unrecognized arguments:" in stderr
    assert "--ttft-trace-sampling-percentage" in stderr


def test_request_time_stats_compatibility_flag():
    assert prepare_server_args(
        ["--model", "x", "--enable-request-time-stats-logging"]
    ).enable_log_request_stats


def test_adaptive_dspark_rejects_synthetic_acceptance():
    argv = [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--sampling-backend",
        "greedy",
        "--grammar-backend",
        "none",
        "--disable-prefill-graph",
        "--enable-dsv41-adaptive-dspark",
    ]
    for length in ("4", "4.5"):
        with pytest.raises(ValueError, match="real acceptance"):
            prepare_server_args(argv + ["--synthetic-acceptance-length", length])


def test_adaptive_dspark_cli_reaches_runtime_and_resets():
    original = global_server_args_dict.copy()
    try:
        args = prepare_server_args(
            [
                "--model",
                "x",
                "--speculative-algorithm",
                "DSPARK",
                "--sampling-backend",
                "greedy",
                "--grammar-backend",
                "none",
                "--disable-prefill-graph",
                "--enable-dsv41-adaptive-dspark",
                "--dsv41-dspark-min-batch-size",
                "64",
            ]
        )
        global_server_args_dict_update(args)
        assert global_server_args_dict["enable_dsv41_adaptive_dspark"] is True
        assert global_server_args_dict["dsv41_dspark_min_batch_size"] == 64
        args = prepare_server_args(["--model", "x"])
        global_server_args_dict_update(args)
        assert global_server_args_dict["enable_dsv41_adaptive_dspark"] is False
        assert global_server_args_dict["dsv41_dspark_min_batch_size"] == 32
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


def test_sampled_adaptive_dspark_requires_recorded_proposals():
    argv = [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--sampling-backend",
        "flashinfer",
        "--grammar-backend",
        "none",
        "--disable-prefill-graph",
        "--enable-dsv41-adaptive-dspark",
    ]
    with pytest.raises(ValueError, match="sampling-stream per-request"):
        prepare_server_args(argv)
    args = prepare_server_args(argv + ["--sampling-stream", "per-request"])
    assert args.speculative_rejection_sample_method == "standard"


@pytest.mark.parametrize(
    "backend, message",
    [("flashinfer", "attention TP1"), ("sonic", "Sonic requires attention TP1")],
)
def test_sampled_adaptive_dspark_rejects_attention_tp(backend, message):
    with pytest.raises(ValueError, match=message):
        prepare_server_args(
            [
                "--model",
                "x",
                "--speculative-algorithm",
                "DSPARK",
                "--sampling-backend",
                backend,
                "--grammar-backend",
                "none",
                "--disable-prefill-graph",
                "--enable-dsv41-adaptive-dspark",
                "--sampling-stream",
                "per-request",
                "--tensor-parallel-size",
                "2",
            ]
        )


def _dp_local_graph_args():
    return [
        "--model",
        "x",
        "--speculative-algorithm",
        "DSPARK",
        "--sampling-backend",
        "greedy",
        "--moe-backend",
        "mega_moe",
        "--enable-dp-local-cuda-graph",
    ]


@pytest.mark.parametrize("backend", ["mega_moe", "deep_gemm_mega_moe"])
@pytest.mark.parametrize("draft_backend", [None, "mega_moe", "deep_gemm_mega_moe"])
@pytest.mark.parametrize("role", ["null", "decode"])
def test_dp_local_cuda_graph_accepts_fixed_greedy(backend, draft_backend, role):
    argv = _dp_local_graph_args() + [
        "--moe-backend",
        backend,
        "--disaggregation-mode",
        role,
        "--data-parallel-size",
        "2",
        "--enable-expert-parallel",
    ]
    if draft_backend is not None:
        argv += ["--draft-moe-backend", draft_backend]
    args = prepare_server_args(argv)
    assert args.enable_dp_local_cuda_graph
    assert not args.enable_dsv41_adaptive_dspark
    assert args.mapping.attn.dp_size == 2


@pytest.mark.parametrize(
    "flag", ["--enable-dsv41-adaptive-dspark", "--enable-adaptive-verify"]
)
def test_dp_local_cuda_graph_accepts_sampled_adaptive(flag):
    args = prepare_server_args(
        _dp_local_graph_args()
        + [
            "--sampling-backend",
            "flashinfer",
            flag,
            "--sampling-stream",
            "per-request",
            "--disable-prefill-graph",
            "--grammar-backend",
            "none",
        ]
    )
    assert args.enable_dp_local_cuda_graph
    assert args.enable_dsv41_adaptive_dspark


def test_dp_local_cuda_graph_sampled_path_keeps_adaptive_validation():
    with pytest.raises(ValueError, match="sampling-stream per-request"):
        prepare_server_args(
            _dp_local_graph_args()
            + [
                "--sampling-backend",
                "flashinfer",
                "--enable-dsv41-adaptive-dspark",
                "--disable-prefill-graph",
                "--grammar-backend",
                "none",
            ]
        )


def test_dp_local_cuda_graph_accepts_sonic():
    argv = _dp_local_graph_args() + [
        "--sampling-backend",
        "sonic",
        "--data-parallel-size",
        "16",
        "--enable-expert-parallel",
        "--disaggregation-mode",
        "decode",
    ]
    args = prepare_server_args(argv)
    assert args.enable_dp_local_cuda_graph
    assert not args.enable_dsv41_adaptive_dspark
    assert args.sampling_backend == "sonic"


@pytest.mark.parametrize(
    "options, message",
    [
        (["--speculative-algorithm", "MTP"], "require DSPARK"),
        (["--moe-backend", "auto"], "MegaMoE for both target and draft"),
        (["--draft-moe-backend", "deep_gemm"], "MegaMoE for both target and draft"),
        (["--enforce-eager"], "require CUDA graphs"),
        (["--disaggregation-mode", "prefill"], "decode-capable worker"),
        (["--disaggregation-mode", "encode"], "decode-capable worker"),
        (["--sampling-backend", "flashinfer"], "sonic sampling, adaptive DSpark"),
        (["--tensor-parallel-size", "2"], "attention/dense/MoE/LM-head TP1"),
        (
            ["--world-size", "2", "--data-parallel-size", "2"],
            "attention/dense/MoE/LM-head TP1",
        ),
        (
            [
                "--world-size",
                "2",
                "--data-parallel-size",
                "2",
                "--enable-expert-parallel",
                "--dense-tp-size",
                "2",
            ],
            "attention/dense/MoE/LM-head TP1",
        ),
        (
            [
                "--world-size",
                "2",
                "--data-parallel-size",
                "2",
                "--enable-expert-parallel",
                "--lm-head-tp-size",
                "2",
            ],
            "attention/dense/MoE/LM-head TP1",
        ),
        (
            [
                "--world-size",
                "2",
                "--data-parallel-size",
                "2",
                "--enable-expert-parallel",
                "--attn-head-tp-size",
                "2",
                "--disaggregation-mode",
                "decode",
                "--disable-prefill-graph",
            ],
            "attention/dense/MoE/LM-head TP1",
        ),
        (["--dp-sampling"], "no DP sampling"),
    ],
)
def test_dp_local_cuda_graph_rejects_unsupported_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        prepare_server_args(_dp_local_graph_args() + options)


@pytest.mark.parametrize(
    "parallel_sizes",
    [
        (2, 1, 1, 1),
        (1, 2, 1, 1),
        (1, 1, 2, 1),
        (1, 1, 1, 2),
    ],
)
def test_dp_local_cuda_graph_rejects_parallel_groups(parallel_sizes):
    args = prepare_server_args(_dp_local_graph_args())
    # Exercise this admission rule independently of earlier topology checks.
    (
        args.pipeline_parallel_size,
        args.kv_parallel_size,
        args.decode_context_parallel_size,
        args.query_context_parallel_size,
    ) = parallel_sizes
    with pytest.raises(ValueError, match="PP1/KVP1/DCP1/QCP1"):
        args.validate_dp_local_cuda_graph()


def test_dp_local_cuda_graph_cli_reaches_runtime_and_resets():
    original = global_server_args_dict.copy()
    try:
        global_server_args_dict_update(prepare_server_args(_dp_local_graph_args()))
        assert global_server_args_dict["enable_dp_local_cuda_graph"] is True
        global_server_args_dict_update(prepare_server_args(["--model", "x"]))
        assert global_server_args_dict["enable_dp_local_cuda_graph"] is False
    finally:
        global_server_args_dict.clear()
        global_server_args_dict.update(original)


@pytest.mark.parametrize("policy", ["lru", "slru", "gds"])
def test_prefix_cache_eviction_keeps_explicit_cost(policy):
    flags = ["--model", "x", "--prefix-cache-evict-policy", policy]
    if policy == "gds":
        flags += ["--prefix-cache-gds-prefill-cost", "0.25", "0.5"]
    args = prepare_server_args(flags)
    assert args.prefix_cache_evict_policy == policy
    assert args.prefix_cache_gds_prefill_cost == (
        [0.25, 0.5] if policy == "gds" else None
    )


@pytest.mark.parametrize(
    "cost", [None, (0, 0), (-1, 0), (1, -1), ("nan", 0), (1, "inf")]
)
def test_gds_requires_valid_explicit_cost(cost):
    flags = ["--model", "x", "--prefix-cache-evict-policy", "gds"]
    if cost is not None:
        flags += ["--prefix-cache-gds-prefill-cost", *map(str, cost)]
    with pytest.raises(ValueError, match="[Gg][Dd][Ss]"):
        prepare_server_args(flags)


def test_lru_refuses_unused_gds_cost():
    with pytest.raises(ValueError, match="gds policy"):
        prepare_server_args(
            ["--model", "x", "--prefix-cache-gds-prefill-cost", "1", "0"]
        )


@pytest.mark.parametrize("cost", [None, [0, 0], [-1, 1], [0, float("nan")]])
def test_gds_disk_requires_valid_explicit_read_cost(cost):
    with pytest.raises(ValueError, match="Disk"):
        ServerArgs(
            model="x",
            prefix_cache_evict_policy="gds",
            prefix_cache_gds_prefill_cost=[1, 0],
            prefix_cache_gds_disk_read_cost=cost,
            disk_tier_paths=["/tmp/ts-disk-config-test"],
            disk_tier_size_gb=1,
            disk_tier_io="psync",
            disk_tier_write_mbps=100,
            kvstore_write_policy="write_back",
        )


def test_gds_disk_read_cost_survives_cli_resolution():
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--prefix-cache-evict-policy",
            "gds",
            "--prefix-cache-gds-prefill-cost",
            "1",
            "0",
            "--prefix-cache-gds-disk-read-cost",
            "0.1",
            "0.000001",
            "--disk-tier-paths",
            "/tmp/ts-disk-config-test",
            "--disk-tier-size-gb",
            "1",
            "--disk-tier-io",
            "psync",
            "--disk-tier-write-mbps",
            "100",
            "--kvstore-write-policy",
            "write_back",
        ]
    )
    assert args.prefix_cache_gds_disk_read_cost == [0.1, 0.000001]


@pytest.mark.parametrize("policy", ["lru", "slru", "gds"])
def test_unused_disk_cost_is_rejected(policy):
    with pytest.raises(ValueError, match="requires gds with a Disk tier"):
        ServerArgs(
            model="x",
            prefix_cache_evict_policy=policy,
            prefix_cache_gds_prefill_cost=[1, 0] if policy == "gds" else None,
            prefix_cache_gds_disk_read_cost=[0, 1],
        )


def test_slru_validation_rules():
    """Verify SLRU requires Host L2 and prefix caching and rejects GDS cost."""
    with pytest.raises(ValueError, match="Host L2"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--disable-kvstore",
                "--prefix-cache-evict-policy",
                "slru",
            ]
        )
    with pytest.raises(ValueError, match="slru requires prefix caching"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--disable-prefix-caching",
                "--disable-kvstore",
                "--prefix-cache-evict-policy",
                "slru",
            ]
        )
    with pytest.raises(ValueError, match="slru requires prefix caching"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--disaggregation-mode",
                "encode",
                "--prefix-cache-evict-policy",
                "slru",
            ]
        )
    with pytest.raises(ValueError, match="gds policy"):
        prepare_server_args(
            [
                "--model",
                "x",
                "--prefix-cache-evict-policy",
                "slru",
                "--prefix-cache-gds-prefill-cost",
                "1",
                "0",
            ]
        )
    shared_l2_json = (
        '{"owner_address": "tcp://127.0.0.1:5555", '
        '"device_names": ["mlx5_0"], '
        '"read_workers": 1, "write_workers": 1, '
        '"request_timeout_ms": 5000, "connect_timeout_ms": 5000, '
        '"scheduler": {"max_writes_in_flight": 4, "max_keys_per_write": 64}}'
    )
    with pytest.raises(
        ValueError, match="slru is not supported with --shared-l2-config"
    ):
        prepare_server_args(
            [
                "--model",
                "x",
                "--disable-kvstore",
                "--shared-l2-config",
                shared_l2_json,
                "--prefix-cache-evict-policy",
                "slru",
            ]
        )


@pytest.mark.parametrize(
    "flags", [["--disable-prefix-caching"], ["--disaggregation-mode", "encode"]]
)
def test_gds_refuses_disabled_prefix_cache(flags):
    with pytest.raises(ValueError, match="gds requires prefix caching"):
        prepare_server_args(
            [
                "--model",
                "x",
                *flags,
                "--prefix-cache-evict-policy",
                "gds",
                "--prefix-cache-gds-prefill-cost",
                "1",
                "0",
            ]
        )
    args = prepare_server_args(
        ["--model", "x", "--disable-prefix-caching", "--disable-kvstore"]
    )
    assert not args.enable_prefix_caching


@pytest.mark.parametrize("algorithm", ["DFLASH", "DSPARK"])
@pytest.mark.parametrize(
    "flag", ["--enable-adaptive-verify", "--enable-dsv41-adaptive-dspark"]
)
def test_adaptive_disallows_fixed_width_output(algorithm, flag):
    if algorithm == "DFLASH" and flag == "--enable-dsv41-adaptive-dspark":
        pytest.skip("DSpark alias is not a DFlash option")
    argv = [
        "--model",
        "x",
        "--speculative-algorithm",
        algorithm,
        "--disable-prefill-graph",
        "--sampling-backend",
        "flashinfer" if algorithm == "DFLASH" else "greedy",
        flag,
        "--enable-output-logprobs",
    ]
    if algorithm == "DFLASH":
        argv += ["--speculative-draft-model-path", "y"]
    with pytest.raises(ValueError, match="full-vocab-top-k does not support"):
        prepare_server_args(
            argv
            + [
                "--full-vocab-top-k",
                "16",
                "--logprob-order",
                "blockwise",
            ]
        )
    with pytest.raises(ValueError, match="adaptive verification does not support"):
        prepare_server_args(argv + ["--enable-output-cumulative-probs"])


def test_dflash_adaptive_rejects_both_simulated_acceptance_modes(monkeypatch):
    argv = [
        "--model",
        "x",
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-draft-model-path",
        "y",
        "--sampling-backend",
        "flashinfer",
        "--enable-adaptive-verify",
        "--disable-prefill-graph",
    ]
    assert prepare_server_args(argv).enable_adaptive_verify
    with pytest.raises(
        ValueError, match="adaptive verification requires real acceptance"
    ):
        prepare_server_args(argv + ["--synthetic-acceptance-length", "2"])
    monkeypatch.setenv("TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN", "2")
    with pytest.raises(ValueError, match="real acceptance"):
        prepare_server_args(argv)


@pytest.mark.parametrize(
    ("algorithm", "adaptive"),
    [("DFLASH", True), ("DFLASH", False), ("DSPARK", True)],
)
def test_explicit_history_capacity_with_adaptive_verify(algorithm, adaptive):
    argv = [
        "--model",
        "unused",
        "--speculative-algorithm",
        algorithm,
        "--sampling-backend",
        "triton" if algorithm == "DFLASH" else "greedy",
        "--disable-prefill-graph",
        "--linear-attn-history-capacity",
        "16",
    ]
    if algorithm == "DFLASH":
        argv += ["--speculative-draft-model-path", "draft"]
    if adaptive:
        argv.append("--enable-adaptive-verify")
    if algorithm == "DFLASH" and adaptive:
        with pytest.raises(ValueError, match="--linear-attn-history-capacity"):
            prepare_server_args(argv)
    else:
        assert prepare_server_args(argv).linear_attn_history_capacity == 16


@pytest.mark.parametrize("adaptive", [False, True])
def test_dp_local_cuda_graph_accepts_sonic_with_adaptive_dspark(adaptive):
    """Verify DP-local CUDA graphs allow Sonic with or without adaptive mode."""
    argv = _dp_local_graph_args() + ["--sampling-backend", "sonic"]
    if adaptive:
        argv.extend(["--enable-dsv41-adaptive-dspark", "--disable-prefill-graph"])
    args = prepare_server_args(argv)
    assert args.enable_dp_local_cuda_graph is True
    assert args.sampling_backend == "sonic"
    assert args.enable_dsv41_adaptive_dspark is adaptive


def test_adaptive_sonic_requires_disabled_prefill_graph():
    with pytest.raises(ValueError, match="disable-prefill-graph"):
        prepare_server_args(
            _dp_local_graph_args()
            + [
                "--sampling-backend",
                "sonic",
                "--enable-dsv41-adaptive-dspark",
            ]
        )


@pytest.mark.parametrize("k", [0, 128])
def test_full_vocab_output_uses_registry_selection(k):
    args = prepare_server_args(
        [
            "--model",
            "x",
            "--enable-output-logprobs",
            "--logprob-order",
            "blockwise",
            "--full-vocab-top-k",
            str(k),
        ]
    )
    assert args.full_vocab_top_k == k


def test_full_vocab_output_rejects_removed_solution_argument():
    with pytest.raises(SystemExit):
        prepare_server_args(["--model", "x", "--full-vocab-top-k-solution", "torch"])


@pytest.mark.parametrize("seconds", [None, 12.5])
def test_cpu_collective_budget_reaches_runtime_arguments(seconds):
    argv = ["--model", "x"]
    if seconds is not None:
        argv += ["--cpu-collective-timeout-seconds", str(seconds)]
    args = prepare_server_args(argv)
    assert args.cpu_collective_timeout_seconds == seconds
    assert (
        ServerArgs(
            model="x", cpu_collective_timeout_seconds=seconds
        ).cpu_collective_timeout_seconds
        == seconds
    )


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
def test_invalid_cpu_collective_budget_is_rejected_before_loading(seconds):
    with pytest.raises(ValueError, match="cpu-collective-timeout-seconds"):
        ServerArgs(model="x", cpu_collective_timeout_seconds=seconds)
    with pytest.raises(ValueError, match="cpu-collective-timeout-seconds"):
        prepare_server_args(
            ["--model", "x", f"--cpu-collective-timeout-seconds={seconds}"]
        )
