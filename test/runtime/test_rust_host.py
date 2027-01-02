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

"""The Python halves of the Rust engine host, without a GPU.

The launcher's half runs against real child processes speaking the host's
control-pipe protocol; the data plane's half drives a real ``DeviceHandle``
and scheduler, with a CPU stand-in for the model executor.
"""

from __future__ import annotations

import contextlib
import gc
import os
import signal
import stat
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import msgspec
import numpy as np
import pytest
import torch

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

from test.l3_test_utils import storage_scheduler  # noqa: E402

from tokenspeed_engine.scheduler import (  # noqa: E402
    AttnKind,
    Cache,
    CacheGroupConfig,
    CacheTransferPolicy,
    ExecutionEvent,
    ForwardEvent,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
)

from tokenspeed.runtime.engine import rank_setup  # noqa: E402
from tokenspeed.runtime.engine import rust_host, zmq_wire  # noqa: E402
from tokenspeed.runtime.engine.io_struct import (  # noqa: E402
    MsgpackEncoder,
    ProfileReq,
    ProfileReqType,
    TokenizedGenerateReqInput,
)
from tokenspeed.runtime.engine.profiler import Profiler  # noqa: E402
from tokenspeed.runtime.engine.rank_setup import request_length_limits  # noqa: E402
from tokenspeed.runtime.engine.rust_host import (  # noqa: E402
    HostBootstrap,
    HostDataPlane,
    host_in_flight_depth,
    resolve_rank_kv_events,
    rust_host_refusals,
    start_rust_host,
    validate_kv_events_cache_groups,
)
from tokenspeed.runtime.engine.scheduler_utils import (  # noqa: E402
    resolve_in_flight_depth,
    should_use_overlap_schedule,
)
from tokenspeed.runtime.execution.device import DeviceHandle  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.execution.types import (  # noqa: E402
    InputLogprobPlan,
    ModelExecutionResult,
    RequestHistorySeeds,
    StopCriteria,
)
from tokenspeed.runtime.multimodal.inputs import (  # noqa: E402
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402
from tokenspeed.runtime.utils.process import receive_ready_messages  # noqa: E402
from tokenspeed.runtime.utils.server_args import PortArgs, ServerArgs  # noqa: E402

# ----------------------------------------------------------------------
# The launcher's side
# ----------------------------------------------------------------------


def test_bootstrap_preserves_gpu_spacing(monkeypatch):
    args = ServerArgs(
        model="unavailable",
        world_size=4,
        nprocs_per_node=2,
        nnodes=2,
        attn_tp_size=4,
        base_gpu_id=1,
        gpu_id_step=2,
    )
    args.mapping.rank = 3

    def unavailable_model(*args, **kwargs):
        raise FileNotFoundError("model weights unavailable")

    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.load_model_config", unavailable_model
    )
    host = HostBootstrap.__new__(HostBootstrap)
    with pytest.raises(FileNotFoundError, match="model weights unavailable"):
        host.__init__(
            args,
            None,
            None,
            None,
            None,
            None,
            peer_outbox=None,
            shared_l2_handle=None,
            replica_memory_transitions=False,
        )
    assert host._gpu_id == 3


def test_the_default_engine_is_served():
    # The Host L2 tier and the retraction snapshot pool are on by default.
    server_args = ServerArgs(model="x")
    assert server_args.enable_kvstore
    assert not server_args.retraction_snapshot_pool_disabled
    assert rust_host_refusals(server_args) == []


def test_unsupported_subsystems_are_named():
    custom = ServerArgs(
        model="x",
        kv_events_config='{"enable_kv_cache_events": true, "publisher": "custom"}',
    )
    assert rust_host_refusals(custom) == ["the KV event publisher 'custom'"]


@pytest.mark.parametrize(
    "config_cli, attn_tp_rank, has_pp, pp_rank, expected_enabled",
    [
        (None, 0, False, 0, False),
        ("", 0, False, 0, False),
        ('{"enable_kv_cache_events": false, "publisher": "zmq"}', 0, False, 0, False),
        ('{"enable_kv_cache_events": true}', 0, False, 0, True),
        ('{"enable_kv_cache_events": true}', 1, False, 0, False),
        ('{"enable_kv_cache_events": true, "publisher": "zmq"}', 0, False, 0, True),
        ('{"enable_kv_cache_events": true, "publisher": "zmq"}', 3, False, 0, False),
        ('{"enable_kv_cache_events": true, "publisher": "zmq"}', 0, True, 0, True),
        ('{"enable_kv_cache_events": true, "publisher": "zmq"}', 1, True, 0, False),
        ('{"enable_kv_cache_events": true, "publisher": "zmq"}', 0, True, 1, False),
        ('{"enable_kv_cache_events": true, "publisher": "zmq"}', 1, True, 1, False),
        ('{"enable_kv_cache_events": true, "publisher": "null"}', 0, False, 0, False),
    ],
)
def test_resolve_rank_kv_events_enables_only_publishing_replica_leader(
    config_cli, attn_tp_rank, has_pp, pp_rank, expected_enabled
):
    enabled, publisher = resolve_rank_kv_events(
        config_cli,
        attn_tp_rank=attn_tp_rank,
        has_pp=has_pp,
        pp_rank=pp_rank,
    )
    assert enabled is expected_enabled
    if expected_enabled:
        assert publisher is not None
        assert publisher.enable_kv_cache_events is True
    else:
        assert publisher is None


def test_resolve_rank_kv_events_tracks_dp_and_pp_mappings():
    cfg = '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5557"}'

    dp_tp_leaders = []
    for rank in range(4):
        dp_tp = ServerArgs(
            model="x",
            attn_tp_size=2,
            data_parallel_size=2,
            dist_init_addr="127.0.0.1:4000",
            kv_events_config=cfg,
        )
        dp_tp.mapping.rank = rank
        enabled, publisher = resolve_rank_kv_events(
            dp_tp.kv_events_config,
            attn_tp_rank=dp_tp.mapping.attn.tp_rank,
            has_pp=dp_tp.mapping.has_pp,
            pp_rank=dp_tp.mapping.pp_rank,
        )
        assert enabled is (publisher is not None)
        if enabled:
            dp_tp_leaders.append((rank, dp_tp.mapping.attn.dp_rank))
    assert dp_tp_leaders == [(0, 0), (2, 1)]

    pp_tp_leaders = []
    for rank in range(4):
        pp_tp = ServerArgs(
            model="x",
            attn_tp_size=2,
            pipeline_parallel_size=2,
            disaggregation_mode="prefill",
            kv_events_config=cfg,
        )
        pp_tp.mapping.rank = rank
        enabled, publisher = resolve_rank_kv_events(
            pp_tp.kv_events_config,
            attn_tp_rank=pp_tp.mapping.attn.tp_rank,
            has_pp=pp_tp.mapping.has_pp,
            pp_rank=pp_tp.mapping.pp_rank,
        )
        assert enabled is (publisher is not None)
        if enabled:
            pp_tp_leaders.append(rank)
    assert pp_tp_leaders == [0]


@pytest.mark.parametrize(
    "bad_cli",
    [
        "{not-valid-json",
        "   ",
        '{"enable_kv_cache_events": true, "publisher": "custom"}',
        '{"enable_kv_cache_events": true, "buffer_steps": -1}',
        '{"enable_kv_cache_events": true, "max_queue_size": -1}',
        '{"enable_kv_cache_events": true, "publisher": "zmq", "buffer_steps": -1}',
        '{"enable_kv_cache_events": true, "publisher": "zmq", "max_queue_size": -1}',
    ],
)
def test_resolve_rank_kv_events_still_validates_malformed_json_on_followers(bad_cli):
    with pytest.raises(ValueError):
        resolve_rank_kv_events(
            bad_cli,
            attn_tp_rank=1,
            has_pp=True,
            pp_rank=1,
        )


@pytest.mark.parametrize(
    "config_cli, expected_leader_enabled",
    [
        (
            '{"enable_kv_cache_events": true, "publisher": "null", "max_queue_size": -1, "buffer_steps": -1, "hwm": -1}',
            False,
        ),
        (
            '{"enable_kv_cache_events": false, "publisher": "zmq", "max_queue_size": -1, "buffer_steps": -1, "hwm": -1}',
            False,
        ),
        (
            '{"enable_kv_cache_events": true, "publisher": "zmq", "hwm": -1}',
            True,
        ),
        (
            '{"enable_kv_cache_events": true, "hwm": -1}',
            True,
        ),
    ],
)
def test_kv_events_config_allows_legacy_unused_fields(
    config_cli, expected_leader_enabled
):
    assert rust_host_refusals(ServerArgs(model="x", kv_events_config=config_cli)) == []
    enabled, publisher = resolve_rank_kv_events(
        config_cli, attn_tp_rank=0, has_pp=False, pp_rank=0
    )
    assert enabled is expected_leader_enabled
    assert (publisher is not None) is expected_leader_enabled
    follower_enabled, follower_publisher = resolve_rank_kv_events(
        config_cli, attn_tp_rank=1, has_pp=False, pp_rank=0
    )
    assert follower_enabled is False
    assert follower_publisher is None


def test_kv_events_refusals_preserves_unknown_publisher_with_unused_fields():
    custom = ServerArgs(
        model="x",
        kv_events_config='{"enable_kv_cache_events": true, "publisher": "custom", "max_queue_size": -1, "buffer_steps": -1, "hwm": -1}',
    )
    assert rust_host_refusals(custom) == ["the KV event publisher 'custom'"]


def _patch_bootstrap(monkeypatch, *, cache_groups, scheduler_cls=None):
    from types import SimpleNamespace

    class _FakeModelConfig:
        context_len = 256
        vocab_size = 1024
        hidden_size = 64
        dtype = torch.bfloat16
        is_multimodal_active = False
        requires_request_token_history = False
        hf_eos_token_id = (2,)
        hf_config = SimpleNamespace(
            model_type="llama", architectures=["LlamaForCausalLM"]
        )
        hf_text_config = SimpleNamespace()
        model_profile = None

        def __init__(self):
            self.tokenizer_kwargs = {}

    class _FakeGeometry:
        prefix_granularity = 16
        num_device_pages = 33
        num_usable_pages = 32
        token_capacity = 512

    fake_specs = SimpleNamespace(
        cache_geometry=_FakeGeometry(),
        cache_groups=tuple(cache_groups),
        num_host_pages=0,
        num_snapshot_pages=1,
        host_group_packing=(),
        max_retracted_requests=0,
        multimodal_encoder_dtype=None,
        cache_storage={},
        supports_prompt_logprobs=False,
        expert_rebalance=None,
        draft_expert_rebalance=None,
        requires_forward_coordination=False,
        spec_num_steps=0,
        require_remote_draft_probs=False,
        replay_retirement_enabled=False,
        cache_state_group_ids=(),
        uses_eager_grammar=False,
        host_cache_block_bytes=0,
        cache_observation_capacity=0,
    )
    fake_device = SimpleNamespace(
        specs=fake_specs,
        handle=SimpleNamespace(),
        transfer=None,
        host_cache=None,
        peer_geometry=None,
        peer_deployment_id=None,
        shared_l2_client_config=None,
        encoder_model_facts=None,
    )

    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.configure_logger", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.install_jit_compile_check", lambda: None
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.maybe_warm_cupti_for_graph_capture",
        lambda: None,
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.load_model_config",
        lambda *a, **k: _FakeModelConfig(),
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.get_tokenizer_dir", lambda *a, **k: ""
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.SmgTokenizer",
        lambda path, eos_token: SimpleNamespace(eos_token_id=2),
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.init_distributed", lambda *a, **k: 1.0
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.build_device_side",
        lambda *a, **k: fake_device,
    )
    if scheduler_cls is not None:
        monkeypatch.setattr(
            "tokenspeed.runtime.engine.rust_host.l3_settings", lambda *a, **k: None
        )
        monkeypatch.setattr(
            "tokenspeed.runtime.engine.rust_host.memory_regions", lambda *a, **k: []
        )
        monkeypatch.setattr(
            "tokenspeed.runtime.engine.rust_host.build_epd_receive",
            lambda *a, **k: None,
        )
        monkeypatch.setattr(
            "tokenspeed.runtime.engine.rust_host.HostDataPlane",
            lambda *a, **k: SimpleNamespace(),
        )
        monkeypatch.setattr(
            "tokenspeed.runtime.engine.rust_host.Scheduler", scheduler_cls
        )
        monkeypatch.setattr(
            "tokenspeed.runtime.engine.rust_host.pg_manager",
            SimpleNamespace(get_process_group=lambda *a, **k: None),
        )


@pytest.mark.parametrize(
    "server_kwargs, rank, expected_enabled",
    [
        (
            {
                "attn_tp_size": 2,
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            0,
            True,
        ),
        (
            {
                "attn_tp_size": 2,
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            1,
            False,
        ),
        (
            {
                "attn_tp_size": 2,
                "pipeline_parallel_size": 2,
                "disaggregation_mode": "prefill",
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            0,
            True,
        ),
        (
            {
                "attn_tp_size": 2,
                "pipeline_parallel_size": 2,
                "disaggregation_mode": "prefill",
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            1,
            False,
        ),
        (
            {
                "attn_tp_size": 2,
                "pipeline_parallel_size": 2,
                "disaggregation_mode": "prefill",
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            2,
            False,
        ),
        (
            {
                "attn_tp_size": 2,
                "pipeline_parallel_size": 2,
                "disaggregation_mode": "prefill",
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            3,
            False,
        ),
        (
            {
                "attn_tp_size": 2,
                "data_parallel_size": 2,
                "dist_init_addr": "127.0.0.1:4000",
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            2,
            True,
        ),
        (
            {
                "attn_tp_size": 2,
                "data_parallel_size": 2,
                "dist_init_addr": "127.0.0.1:4000",
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            3,
            False,
        ),
        (
            {
                "attn_tp_size": 2,
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "null"}',
            },
            0,
            False,
        ),
    ],
)
def test_bootstrap_wires_kv_events_only_on_publishing_replica_leader(
    monkeypatch, server_kwargs, rank, expected_enabled
):
    args = ServerArgs(model="fake", enable_memory_saver=False, **server_kwargs)
    args.mapping.rank = rank
    port_args = PortArgs.init_new(args)

    captured: dict[str, object] = {}

    class _FakeScheduler:
        def __init__(self, cfg):
            captured["scheduler_cfg"] = cfg

        def max_single_request_tokens(self):
            return 256

    _patch_bootstrap(
        monkeypatch,
        cache_groups=(
            CacheGroupConfig(
                group_id="full_attention",
                block_granularity=16,
                total_pages=33,
                attn_kind=AttnKind.Full,
            ),
        ),
        scheduler_cls=_FakeScheduler,
    )

    host = HostBootstrap(
        args,
        port_args,
        None,
        None,
        None,
        None,
        peer_outbox=None,
        shared_l2_handle=None,
        replica_memory_transitions=False,
    )
    assert captured["scheduler_cfg"].enable_kv_cache_events is expected_enabled
    assert host.config.kv_events is expected_enabled
    assert (host.config.kv_events_publisher is not None) is expected_enabled


def test_validate_kv_events_cache_groups_rejects_non_full_layouts():
    full = CacheGroupConfig(
        group_id="full_attention",
        block_granularity=16,
        total_pages=33,
        attn_kind=AttnKind.Full,
    )
    state = CacheGroupConfig(
        group_id="state",
        block_granularity=0,
        total_pages=33,
        attn_kind=AttnKind.State,
    )
    swa = CacheGroupConfig(
        group_id="swa",
        block_granularity=16,
        total_pages=33,
        attn_kind=AttnKind.SlidingWindow,
        sliding_window_tokens=16,
    )
    zmq_cfg = '{"enable_kv_cache_events": true, "publisher": "zmq"}'
    default_pub_cfg = '{"enable_kv_cache_events": true}'
    null_cfg = '{"enable_kv_cache_events": true, "publisher": "null"}'
    custom_cfg = '{"enable_kv_cache_events": true, "publisher": "custom"}'
    off_cfg = '{"enable_kv_cache_events": false, "publisher": "zmq"}'

    for bad_groups in ([state], [swa], [state, swa]):
        for cfg in (zmq_cfg, default_pub_cfg):
            with pytest.raises(ValueError, match="continuous Full/history cache group"):
                validate_kv_events_cache_groups(cfg, bad_groups)
        # Non-publishing configs do not enable C++ KV events on any rank.
        validate_kv_events_cache_groups(null_cfg, bad_groups)
        validate_kv_events_cache_groups(off_cfg, bad_groups)
        validate_kv_events_cache_groups(None, bad_groups)
        with pytest.raises(ValueError, match="Unsupported KV event publisher"):
            validate_kv_events_cache_groups(custom_cfg, bad_groups)

    # Empty cache_groups is deferred to C++ capacity validation on every rank.
    validate_kv_events_cache_groups(zmq_cfg, [])
    # Layouts with at least one Full group remain valid.
    validate_kv_events_cache_groups(zmq_cfg, [full])
    validate_kv_events_cache_groups(zmq_cfg, [full, state, swa])


@pytest.mark.parametrize(
    "server_kwargs, rank",
    [
        (
            {
                "attn_tp_size": 2,
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            0,
        ),
        (
            {
                "attn_tp_size": 2,
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            1,
        ),
        (
            {
                "attn_tp_size": 2,
                "pipeline_parallel_size": 2,
                "disaggregation_mode": "prefill",
                "kv_events_config": '{"enable_kv_cache_events": true, "publisher": "zmq"}',
            },
            2,
        ),
    ],
)
def test_bootstrap_rejects_non_full_cache_groups_symmetrically_on_followers(
    monkeypatch, server_kwargs, rank
):
    args = ServerArgs(
        model="fake",
        enable_memory_saver=False,
        enable_kvstore=False,
        **server_kwargs,
    )
    args.mapping.rank = rank
    port_args = PortArgs.init_new(args)

    state_kwargs = {
        "group_id": "state",
        "block_granularity": 0,
        "total_pages": 33,
        "attn_kind": AttnKind.State,
    }
    if server_kwargs.get("disaggregation_mode") == "prefill":
        state_kwargs["transfer_policy"] = CacheTransferPolicy.LatestSnapshot

    _patch_bootstrap(
        monkeypatch,
        cache_groups=(CacheGroupConfig(**state_kwargs),),
    )

    with pytest.raises(ValueError, match="continuous Full/history cache group"):
        HostBootstrap(
            args,
            port_args,
            None,
            None,
            None,
            None,
            peer_outbox=None,
            shared_l2_handle=None,
            replica_memory_transitions=False,
        )


def test_the_subsystems_ported_to_the_host_are_served():
    served = [
        ServerArgs(model="x", enable_metrics=True, enable_log_request_stats=True),
        ServerArgs(model="x", kvstore_storage_backend="memory"),
        ServerArgs(model="x", kv_events_config='{"enable_kv_cache_events": true}'),
        ServerArgs(
            model="x",
            attn_tp_size=2,
            kv_parallel_size=2,
            decode_context_parallel_size=2,
        ),
    ]
    for server_args in served:
        assert rust_host_refusals(server_args) == []


def test_tensor_and_data_parallel_layouts_are_served():
    assert rust_host_refusals(ServerArgs(model="x", attn_tp_size=4)) == []
    data_parallel = ServerArgs(
        model="x",
        attn_tp_size=2,
        data_parallel_size=2,
        dist_init_addr="127.0.0.1:4000",
    )
    assert data_parallel.mapping.has_attn_dp
    assert rust_host_refusals(data_parallel) == []


def test_both_pd_roles_are_served_with_layerwise_streaming():
    def pd(mode: str, **fields) -> ServerArgs:
        return ServerArgs(
            model="x",
            disaggregation_mode=mode,
            disaggregation_transfer_backend="mooncake",
            **fields,
        )

    assert rust_host_refusals(pd("decode")) == []
    assert rust_host_refusals(pd("prefill")) == []
    assert rust_host_refusals(pd("prefill", disaggregation_layerwise_interval=0)) == []


def _fake_host(tmp_path, body: str) -> str:
    """An executable taking the host's command line, running ``body`` with
    ``connection`` and ``python`` bound."""
    path = tmp_path / "ts-host"
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent("""
            import sys, time
            from multiprocessing.connection import Connection
            args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
            python = args["--python"]
            connection = Connection(int(args["--control-fd"]))
            """) + textwrap.dedent(body))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _rank_args(rank: int) -> tuple[ServerArgs, PortArgs]:
    server_args = ServerArgs(model="x")
    server_args.mapping.rank = rank
    return server_args, PortArgs.init_new(server_args)


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("enable_async_logging", [False, True])
def test_the_launcher_hands_a_host_its_rank_and_hears_it_ready(
    tmp_path, enable_async_logging, device
):
    binary = _fake_host(
        tmp_path,
        """
        import os
        assert set(args) == {"--python", "--control-fd", "--enable-async-logging"}
        server_args, port_args, relay = connection.recv()
        connection.send({"status": "ready", "rank": server_args.mapping.rank,
                         "python": python, "relay": relay,
                         "async_logging": args["--enable-async-logging"],
                         "device": os.environ["TS_HOST_DEVICE"]})
        time.sleep(600)
        """,
    )
    server_args = ServerArgs(
        model="x",
        device=device,
        disable_prefill_graph=device == "npu",
        disable_pdl=device == "npu",
        enable_memory_saver=False,
    )
    server_args.mapping.rank = 3
    port_args = PortArgs.init_new(server_args)
    server_args.enable_async_logging = enable_async_logging
    proc, reader = start_rust_host(
        binary, server_args, port_args, nullcontext(), "ipc:///tmp/relay", False
    )
    try:
        (ready,) = receive_ready_messages([reader], [proc])
        assert ready == {
            "status": "ready",
            "rank": 3,
            "python": sys.executable,
            "relay": "ipc:///tmp/relay",
            "async_logging": str(enable_async_logging).lower(),
            "device": device,
        }
        assert proc.is_alive() and proc.exitcode is None
    finally:
        proc.terminate()
        proc.join(timeout=10)
    assert not proc.is_alive()
    assert proc.exitcode == -signal.SIGTERM


@pytest.mark.parametrize(
    "level, override, expected",
    [
        ("DEBUG", {}, ("debug", "debug")),
        ("WARNING", {}, ("warn", "warning")),
        ("CRITICAL", {}, ("error", "critical")),
        ("FATAL", {}, ("error", "critical")),
        (
            "error",
            {"TS_HOST_LOG": "ts_pd=debug", "SPDLOG_LEVEL": "off"},
            ("ts_pd=debug", "off"),
        ),
    ],
)
def test_spawned_host_inherits_engine_log_level(
    tmp_path, monkeypatch, level, override, expected
):
    for key in ("TS_HOST_LOG", "SPDLOG_LEVEL"):
        monkeypatch.delenv(key, raising=False)
    for key, value in override.items():
        monkeypatch.setenv(key, value)
    binary = _fake_host(
        tmp_path,
        """
        import os
        connection.recv()
        connection.send({"status": "ready", "levels": (os.environ["TS_HOST_LOG"], os.environ["SPDLOG_LEVEL"])})
        time.sleep(600)
    """,
    )
    args, ports = _rank_args(0)
    args.log_level = level
    proc, reader = start_rust_host(binary, args, ports, nullcontext(), None, False)
    try:
        (ready,) = receive_ready_messages([reader], [proc])
        assert ready["levels"] == expected
    finally:
        proc.terminate()
        proc.join(timeout=10)


@pytest.mark.parametrize(
    "inherited_preload, expected_preload",
    [
        ("", "libm.so.6"),
        ("libm.so.6", "libm.so.6"),
        ("libm.so.6:libc.so.6", "libm.so.6:libc.so.6"),
    ],
)
def test_spawned_host_inherits_start_context_environment(
    tmp_path, monkeypatch, inherited_preload, expected_preload
):
    from contextlib import contextmanager

    key = "TS_TEST_LAUNCH_CONTEXT"
    monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LD_PRELOAD", inherited_preload)

    @contextmanager
    def configure_child():
        with monkeypatch.context() as scoped:
            scoped.setenv(key, "configured")
            scoped.setenv("LD_PRELOAD", f"libm.so.6:{inherited_preload}")
            yield

    binary = _fake_host(
        tmp_path,
        """
        import os
        connection.recv()
        connection.send({"status": "ready", "context": os.environ.get("TS_TEST_LAUNCH_CONTEXT"),
                         "preload": os.environ.get("LD_PRELOAD")})
        time.sleep(600)
        """,
    )
    proc, reader = start_rust_host(
        binary, *_rank_args(0), configure_child(), None, False
    )
    try:
        (ready,) = receive_ready_messages([reader], [proc])
        assert ready["context"] == "configured"
        assert ready["preload"] == expected_preload
        assert key not in os.environ
        assert os.environ["LD_PRELOAD"] == inherited_preload
    finally:
        reader.close()
        proc.terminate()
        proc.join(timeout=10)


@pytest.mark.parametrize(
    "role,mib,global_mode,per_size,env,set_default",
    [
        ("decode", 512, "always [madvise] never", "[inherit]", {}, True),
        ("prefill", 512, "[never]", "[always]", {}, True),
        ("null", 512, "[madvise]", "[inherit]", {}, True),
        ("encode", 512, "[always]", "[inherit]", {}, True),
        ("decode", 1024, "[never]", "[madvise]", {}, True),
        ("decode", 512, "[always]", None, {}, True),
        ("decode", 512, "[always]", "always inherit madvise [never]", {}, False),
        ("decode", 512, "[never]", "[inherit]", {}, False),
        ("decode", 512, "[never]", None, {}, False),
        ("decode", 2, "[always]", "[inherit]", {}, False),
        ("decode", None, "[always]", None, {}, False),
        ("decode", 512, None, "[inherit]", {}, False),
        ("decode", 512, "[always]", "unreadable policy", {}, False),
        ("decode", 512, "[always]", None, {"MIMALLOC_ALLOW_THP": "1"}, False),
        ("prefill", 512, "[always]", None, {"mimalloc_allow_thp": "2"}, False),
    ],
)
def test_host_thp_policy(
    tmp_path, monkeypatch, role, mib, global_mode, per_size, env, set_default
):
    """Verify the host launcher's transparent huge page (THP) allocator default.

    Covers per-size and global THP policy precedence, malformed or missing
    sysfs data, rank roles, and explicit environment overrides.
    """

    def parent_options():
        """Return parent THP allocator overrides, matched case-insensitively."""
        return {
            k: v for k, v in os.environ.items() if k.upper() == "MIMALLOC_ALLOW_THP"
        }

    for key in parent_options():
        monkeypatch.delenv(key)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    monkeypatch.setattr("tokenspeed.runtime.engine.rust_host._THP_ROOT", tmp_path)
    if mib is not None:
        (tmp_path / "hpage_pmd_size").write_text(f"{mib << 20}\n")
    if global_mode is not None:
        (tmp_path / "enabled").write_text(global_mode)
    if per_size is not None:
        directory = tmp_path / f"hugepages-{mib * 1024}kB"
        directory.mkdir()
        (directory / "enabled").write_text(per_size)

    binary = _fake_host(
        tmp_path,
        """
        import os
        connection.recv_bytes()
        thp = {k: v for k, v in os.environ.items() if k.upper() == "MIMALLOC_ALLOW_THP"}
        connection.send({"status": "ready", "thp": thp})
        time.sleep(600)
        """,
    )
    args = ServerArgs(
        model="x",
        disaggregation_mode=role,
        disaggregation_transfer_backend="mooncake",
    )
    args.mapping.rank = 0
    proc, reader = start_rust_host(
        binary, args, PortArgs.init_new(args), nullcontext(), None, False
    )
    try:
        (ready,) = receive_ready_messages([reader], [proc])
        assert ready["thp"] == ({"MIMALLOC_ALLOW_THP": "0"} if set_default else env)
        assert parent_options() == env
    finally:
        reader.close()
        proc.terminate()
        proc.join(timeout=10)


def test_a_host_that_dies_before_ready_fails_the_launch(tmp_path):
    binary = _fake_host(tmp_path, "connection.recv()\nsys.exit(3)\n")
    proc, reader = start_rust_host(binary, *_rank_args(0), nullcontext(), None, False)
    with pytest.raises(RuntimeError, match="Scheduler process 0"):
        receive_ready_messages([reader], [proc])
    proc.join(timeout=10)
    assert proc.exitcode == 3


@pytest.mark.parametrize("completion", ["join", "exitcode"])
def test_confirmed_host_exit_retires_live_gauges_and_keeps_counters(
    tmp_path, monkeypatch, completion
):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(metrics))
    binary = _fake_host(
        tmp_path,
        """
        import os
        from pathlib import Path
        connection.recv()
        leaf = Path(os.environ['PROMETHEUS_MULTIPROC_DIR']) / 'rust' / f'{os.getpid()}-0'
        leaf.mkdir(parents=True)
        os.environ['PROMETHEUS_MULTIPROC_DIR'] = str(leaf)
        from prometheus_client import Counter, Gauge
        Counter('host_lifetime_probe', 'Lifetime counter').inc(4)
        Gauge('host_live_probe', 'Live gauge', multiprocess_mode='livemax').set(7)
        connection.send({'status': 'ready', 'leaf': str(leaf)})
        connection.recv()
        """,
    )
    proc, reader = start_rust_host(binary, *_rank_args(0), nullcontext(), None, False)
    try:
        ready = reader.recv()
        leaf = Path(ready["leaf"])
        gauge = leaf / f"gauge_livemax_{proc.pid}.db"
        counter = leaf / f"counter_{proc.pid}.db"
        assert gauge.exists() and counter.exists()
        proc.join(timeout=0)
        assert proc.is_alive() and gauge.exists()
        # Cleanup belongs to the captured child directory, not a later parent
        # environment change or the moment terminate/kill sends a signal.
        other = tmp_path / "another-launch"
        other.mkdir()
        monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(other))
        if completion == "join":
            reader.send("exit")
            proc.join(timeout=10)
            assert proc.exitcode == 0
        else:
            proc.kill()
            deadline = time.monotonic() + 10
            while proc.is_alive():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            # is_alive is also called from a signal handler; it must not do I/O.
            assert gauge.exists()
            assert proc.exitcode == -signal.SIGKILL
        assert not gauge.exists()
        assert counter.exists()
        proc.join(timeout=0)
        assert counter.exists()
    finally:
        reader.close()
        proc.kill()
        proc.join(timeout=10)


def test_a_failed_host_spawn_reaps_and_cleans_its_live_gauges(tmp_path, monkeypatch):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(metrics))
    binary = _fake_host(
        tmp_path,
        """
        import os
        from pathlib import Path
        leaf = Path(os.environ['PROMETHEUS_MULTIPROC_DIR']) / 'rust' / f'{os.getpid()}-0'
        leaf.mkdir(parents=True)
        os.environ['PROMETHEUS_MULTIPROC_DIR'] = str(leaf)
        from prometheus_client import Counter, Gauge
        Counter('early_host_lifetime', 'Lifetime counter').inc(2)
        Gauge('early_host_live', 'Live gauge', multiprocess_mode='livemax').set(3)
        connection.close()
        """,
    )
    args, ports = _rank_args(0)
    # Exceed the pipe buffer so a host closing it before reading cannot look
    # like a completed bootstrap send. All process and metric I/O is real.
    args.model = "x" * (4 << 20)
    with pytest.raises((BrokenPipeError, ConnectionResetError)):
        start_rust_host(binary, args, ports, nullcontext(), None, False)
    assert list((metrics / "rust").glob("*/counter_*.db"))
    assert not list((metrics / "rust").glob("*/gauge_livemax_*.db"))


@pytest.mark.parametrize(
    "algorithm, backend, adaptive, adaptive_dspark, draft_arch, expected",
    [
        (None, "deepinfer", False, False, None, False),
        ("DUMMY", "deepinfer", False, False, None, False),
        ("DFLASH", "deepinfer", False, False, None, True),
        ("EAGLE3", "deepinfer", False, False, None, True),
        ("MTP", "deepinfer", False, False, None, True),
        ("DFLASH", "triton", True, False, None, False),
        ("DFLASH", "flashinfer", False, False, None, False),
        ("DFLASH", "flashinfer", True, False, None, True),
        ("DFLASH", "sonic", True, False, None, False),
        ("DSPARK", "deepinfer", False, False, "DSparkDraftModel", True),
        ("DSPARK", "deepinfer", False, False, "DeepseekV41ForCausalLMDSpark", True),
        ("DSPARK", "deepinfer", True, True, "DeepseekV41ForCausalLMDSpark", True),
        ("DSPARK", "greedy", True, True, "DeepseekV41ForCausalLMDSpark", False),
        ("DSPARK", "sonic", True, True, "DeepseekV41ForCausalLMDSpark", True),
        ("DSPARK", "greedy", False, False, "DeepseekV41ForCausalLMDSpark", False),
        ("DSPARK", "flashinfer", False, False, "DeepseekV41ForCausalLMDSpark", True),
        ("DSPARK", "sonic", False, False, "DeepseekV41ForCausalLMDSpark", True),
        ("DSPARK", "triton", False, False, "DeepseekV41ForCausalLMDSpark", False),
        ("DSPARK", "flashinfer", False, False, "DSparkDraftModel", False),
        ("DSPARK", "sonic", False, False, "DSparkDraftModel", False),
        ("DSPARK", "flashinfer", False, False, None, False),
    ],
)
def test_uses_draft_position_hash_covers_all_position_keyed_modes(
    algorithm, backend, adaptive, adaptive_dspark, draft_arch, expected
):
    assert (
        rank_setup.uses_draft_position_hash(
            speculative_algorithm=algorithm,
            sampling_backend=backend,
            enable_adaptive_verify=adaptive,
            enable_dsv41_adaptive_dspark=adaptive_dspark,
            draft_architecture=draft_arch,
        )
        is expected
    )


def test_request_length_limits_only_rejects_position_hashed_modes(monkeypatch):
    monkeypatch.setattr(rank_setup, "_draft_pos_hash_limit", lambda: 10_000_019)
    args = dict(
        context_len=10_000_019,
        max_single_request_tokens=10_000_019,
        decode_input_tokens=1,
        max_kv_page_num=0,
        prefix_granularity=128,
    )
    assert request_length_limits(**args) == (10_000_019, 10_000_018)
    assert request_length_limits(
        context_len=10_000_018,
        max_single_request_tokens=10_000_018,
        decode_input_tokens=1,
        max_kv_page_num=0,
        prefix_granularity=128,
        use_draft_position_hash=True,
    ) == (10_000_018, 10_000_017)
    with pytest.raises(ValueError, match="must be < DRAFT_POS_HASH_MUL"):
        request_length_limits(**args, use_draft_position_hash=True)


def test_request_length_limits_fails_closed_when_draft_pos_hash_limit_unavailable(
    monkeypatch,
):
    import builtins

    args = dict(
        context_len=10_000_019,
        max_single_request_tokens=10_000_019,
        decode_input_tokens=1,
        max_kv_page_num=0,
        prefix_granularity=128,
        use_draft_position_hash=True,
    )
    monkeypatch.setitem(
        sys.modules, "tokenspeed_kernel.ops.sampling.packed_verify", None
    )
    with pytest.raises(ImportError):
        request_length_limits(**args)

    real_import = builtins.__import__

    def _raising_import(name, *import_args, **import_kwargs):
        if name == "tokenspeed_kernel.ops.sampling.packed_verify":
            raise RuntimeError("kernel unavailable")
        return real_import(name, *import_args, **import_kwargs)

    monkeypatch.setattr(builtins, "__import__", _raising_import)
    with pytest.raises(RuntimeError, match="kernel unavailable"):
        request_length_limits(**args)


@pytest.mark.parametrize("backend", ["sonic"])
def test_bootstrap_rejects_v41_dspark_at_or_above_draft_pos_hash_limit(
    monkeypatch, backend
):
    from types import SimpleNamespace

    args = ServerArgs(
        model="fake",
        speculative_algorithm="DSPARK",
        sampling_backend=backend,
        enable_memory_saver=False,
    )
    args.mapping.rank = 0
    port_args = PortArgs.init_new(args)

    class _FakeScheduler:
        def __init__(self, cfg):
            del cfg

        def max_single_request_tokens(self):
            return 256

    _patch_bootstrap(
        monkeypatch,
        cache_groups=(
            CacheGroupConfig(
                group_id="full_attention",
                block_granularity=16,
                total_pages=33,
                attn_kind=AttnKind.Full,
            ),
        ),
        scheduler_cls=_FakeScheduler,
    )

    def _fake_load_model_config(server_args, model_path, *, draft_of):
        del server_args, model_path
        arch = (
            "DeepseekV41ForCausalLMDSpark"
            if draft_of is not None
            else "DeepseekV41ForCausalLM"
        )
        return SimpleNamespace(
            context_len=256,
            vocab_size=1024,
            hidden_size=64,
            dtype=torch.bfloat16,
            is_multimodal_active=False,
            requires_request_token_history=False,
            hf_eos_token_id=(2,),
            hf_config=SimpleNamespace(model_type="deepseek_v41", architectures=[arch]),
            hf_text_config=SimpleNamespace(),
            model_profile=None,
            tokenizer_kwargs={},
            dspark_prefix_replay_tokens=0,
        )

    monkeypatch.setattr(
        "tokenspeed.runtime.engine.rust_host.load_model_config",
        _fake_load_model_config,
    )
    monkeypatch.setattr(rank_setup, "_draft_pos_hash_limit", lambda: 256)

    with pytest.raises(ValueError, match="must be < DRAFT_POS_HASH_MUL"):
        HostBootstrap(
            args,
            port_args,
            None,
            None,
            None,
            None,
            peer_outbox=None,
            shared_l2_handle=None,
            replica_memory_transitions=False,
        )


def test_request_length_limits_reserve_the_first_decode_window():
    assert request_length_limits(
        context_len=4096,
        max_single_request_tokens=1000,
        decode_input_tokens=4,
        max_kv_page_num=0,
        prefix_granularity=128,
    ) == (1000, 996)
    with pytest.raises(RuntimeError, match="cannot admit one request"):
        request_length_limits(
            context_len=4096,
            max_single_request_tokens=4,
            decode_input_tokens=4,
            max_kv_page_num=0,
            prefix_granularity=128,
        )


@pytest.mark.parametrize(
    "pages,max_input,valid",
    [
        (0, 4095, True),
        (16, 2047, True),
        (16, 2048, False),
        (16, 2049, False),
        (17, 2048, True),
    ],
)
def test_prefill_kv_capacity_must_exceed_the_unchanged_prompt_limit(
    pages, max_input, valid
):
    args = dict(
        context_len=max_input + 1,
        max_single_request_tokens=max_input + 32,
        decode_input_tokens=1,
        max_kv_page_num=pages,
        prefix_granularity=128,
    )
    if valid:
        assert request_length_limits(**args) == (max_input + 1, max_input)
    else:
        with pytest.raises(ValueError, match="greater than max_req_input_len"):
            request_length_limits(**args)


# ----------------------------------------------------------------------
# The rank's in-flight depth
# ----------------------------------------------------------------------

# (disaggregation_mode, pp_size, disable_overlap_schedule) -> in-flight depth.
_IN_FLIGHT_DEPTHS = {
    ("null", 1, False): 1,
    ("null", 1, True): 0,
    ("decode", 1, False): 1,
    ("decode", 1, True): 0,
    # The prefill role commits one chunk behind.
    ("prefill", 1, False): 1,
    ("prefill", 1, True): 0,
    # An encode rank runs no LM loop.
    ("encode", 1, False): 0,
    ("encode", 1, True): 0,
    # The chunk pipeline keeps one forward per stage in flight, overlap
    # disabled or not.
    ("prefill", 2, False): 2,
    ("prefill", 2, True): 2,
    ("prefill", 4, False): 4,
    ("null", 2, False): 2,
}


@pytest.mark.parametrize("mode, pp_size, disabled", sorted(_IN_FLIGHT_DEPTHS))
def test_the_in_flight_depth_per_role_pipeline_and_overlap_flag(
    mode, pp_size, disabled
):
    depth = resolve_in_flight_depth(
        disable_overlap_schedule=disabled,
        disaggregation_mode=mode,
        pp_size=pp_size,
    )

    assert depth == _IN_FLIGHT_DEPTHS[mode, pp_size, disabled]


def test_a_prefill_rank_runs_one_chunk_ahead_without_the_overlap_schedule():
    def prefill(**fields) -> ServerArgs:
        return ServerArgs(
            model="x",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            **fields,
        )

    server_args = prefill()
    assert host_in_flight_depth(server_args) == 1
    # It reserves no decode KV for the forward in flight: the role never
    # decodes locally.
    assert not should_use_overlap_schedule(
        disable_overlap_schedule=server_args.disable_overlap_schedule,
        disaggregation_mode=server_args.disaggregation_mode,
    )
    assert host_in_flight_depth(prefill(disable_overlap_schedule=True)) == 0
    assert host_in_flight_depth(prefill(pipeline_parallel_size=2)) == 2


# ----------------------------------------------------------------------
# The data plane's side
# ----------------------------------------------------------------------


class _LandedCopy:
    """The CPU stand-in for a result's copy event: already landed; counts
    the waits on it."""

    def __init__(self) -> None:
        self.waits = 0

    def synchronize(self) -> None:
        self.waits += 1


class _CpuExecutor:
    """Stands in for the model executor: samples ``100 + row`` per row and
    records what each forward was given."""

    def __init__(self, *, output_token_cumulative_probs: torch.Tensor | None) -> None:
        self.device = "cpu"
        self.default_stream = "default-stream"
        self.execution_stream = "execution-stream"
        self.output_token_cumulative_probs: torch.Tensor | None = (
            output_token_cumulative_probs
        )
        # Draft rounds settled by the data plane's non-forward tasks.
        self.settles = 0
        self.runtime_states = RuntimeStates(
            req_pool_size=4,
            input_vocab_size=512,
            vocab_size=512,
            output_length=1,
            device="cpu",
        )
        self.forwards: list[tuple[list[str], list, tuple]] = []
        self.dp_metadata: list = []
        self.idle_forwards: list = []
        self.logprob_plans: list = []
        self.history_seeds: list = []
        self.grammar_inputs: list = []

    def execute_forward_op(self, forward_op, sampling_params_list, **kwargs):
        rows = len(forward_op.request_ids)
        self.runtime_states.bind_stop_criteria(
            kwargs["admission_ids"],
            forward_op.request_pool_indices,
            kwargs["stop_criteria"],
        )
        self.dp_metadata.append(kwargs["dp_metadata"])
        self.forwards.append(
            (
                list(forward_op.request_ids),
                list(sampling_params_list),
                kwargs["stop_criteria"],
            )
        )
        self.history_seeds.append(kwargs["request_history_seeds"])
        self.grammar_inputs.append(kwargs["grammar_inputs"])
        plan = kwargs["input_logprob_plan"]
        sampled_top_k = kwargs["sampled_top_k"]
        self.logprob_plans.append((plan, sampled_top_k))
        # Each gathered prompt row's logprob is -position/10, its top-k
        # alternatives the row's position and k - 1 more.
        positions = (
            [
                start + j
                for start, count in zip(plan.position_starts, plan.counts)
                for j in range(count)
            ]
            if plan is not None
            else []
        )

        def alternatives(firsts: list[int], k: int):
            values = [[-first / 10 - r for r in range(k)] for first in firsts]
            ids = [[first + r for r in range(k)] for first in firsts]
            return torch.tensor(values), torch.tensor(ids)

        input_top = alternatives(positions, plan.top_k) if plan and plan.top_k else None
        # Each token id the plan names scores -id/100.
        token_ids = np.frombuffer(plan.token_ids, dtype="<i4") if plan else []
        output_top = (
            alternatives(list(range(100, 100 + rows)), sampled_top_k)
            if sampled_top_k
            else None
        )
        return ModelExecutionResult(
            output_tokens=torch.arange(100, 100 + rows, dtype=torch.int32),
            output_lengths=torch.ones(rows, dtype=torch.int32),
            output_logprobs=torch.full((rows,), -0.5),
            output_token_cumulative_probs=self.output_token_cumulative_probs,
            copy_event=_LandedCopy(),
            input_token_logprobs=(
                torch.tensor([-p / 10 for p in positions]) if plan is not None else None
            ),
            input_logprob_plan=plan,
            input_top_logprobs_val=input_top[0] if input_top else None,
            input_top_logprobs_idx=input_top[1] if input_top else None,
            input_token_ids_logprobs=(
                torch.tensor([-int(i) / 100 for i in token_ids])
                if len(token_ids)
                else None
            ),
            output_top_logprobs_val=output_top[0] if output_top else None,
            output_top_logprobs_idx=output_top[1] if output_top else None,
        )

    def execute_idle_forward(self, dp_metadata) -> None:
        self.idle_forwards.append(dp_metadata)

    def complete_pending_drafting(self) -> None:
        # No drafter: no round is ever pending, only the call recorded.
        self.settles += 1

    def zero_cache_pages(self, pages, *, stream) -> None:
        pass

    def copy_cache_pages(self, copies) -> None:
        pass


def _scheduler(*, max_batch_size: int) -> Scheduler:
    config = SchedulerConfig()
    config.prefix_granularity = 16
    config.max_scheduled_tokens = 64
    config.max_batch_size = max_batch_size
    config.max_resident_requests = max_batch_size
    config.num_device_pages = 64
    config.num_snapshot_pages = 1
    config.cache_groups = [
        CacheGroupConfig(
            group_id="full_attention",
            block_granularity=16,
            total_pages=64,
            attn_kind=AttnKind.Full,
        )
    ]
    return Scheduler(config)


def _resolved(rid: str, **fields) -> SamplingParams:
    """Parameters as the control plane admits them."""
    params = SamplingParams(**fields)
    params.resolve_seed(rid)
    params.normalize(None)
    return params


def _data_plane(
    handle: DeviceHandle,
    *,
    defer_recurrent_state=False,
    epd_publisher=None,
    prefills=True,
) -> HostDataPlane:
    """A text-only rank's data plane over ``handle``, of an aggregated engine
    unless ``prefills`` is off."""
    server_args = ServerArgs(model="x")
    server_args.mapping.rank = 0
    return HostDataPlane(
        handle,
        Profiler(
            server_args=server_args,
            device=handle,
            attn_mapping=server_args.mapping.attn,
            sync_size=1,
            sync_group=None,
            host_spans=None,
        ),
        {},
        report_compiles=False,
        max_encoder_tokens=None,
        attn_tp_cpu_group=None,
        epd_publisher=epd_publisher,
        replica_memory_transitions=False,
        starting=False,
        defer_recurrent_state=defer_recurrent_state,
        prefills=prefills,
    )


@pytest.fixture
def executor():
    return _CpuExecutor(output_token_cumulative_probs=None)


@pytest.mark.parametrize(
    "history_prefix,history_tokens", [(2, [7, 8]), (9, [7, 8]), (9, [])]
)
def test_the_data_plane_runs_a_plan_with_the_admitted_requests(
    executor, history_prefix, history_tokens
):
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    params = _resolved("r1", temperature=0.0, max_new_tokens=8, stop_token_ids={9})
    plane.admit([("r1", 1, msgspec.msgpack.encode(params), [2, 9], 11, None)])
    scheduler = _scheduler(max_batch_size=4)
    spec = RequestSpec()
    spec.request_id = "r1"
    spec.tokens = [1, 2, 3]
    spec.max_new_tokens = 8
    scheduler.submit_requests([spec])

    pending = plane.execute(
        scheduler.next_execution_plan(),
        None,
        None,
        None,
        (None, 0),
        ([1], [history_prefix], [history_tokens]),
    )

    assert pending is not None
    completed = plane.complete(pending)
    assert completed[0].tolist() == [100]
    assert completed[1].tolist() == [1]
    assert completed[2].tolist() == [-0.5]
    # The stand-in executor reports no request ends.
    assert completed[3:] == (None,) * 8
    ((rids, sampling_params, stop_criteria),) = executor.forwards
    assert rids == ["r1"]
    assert sampling_params == [params]
    assert stop_criteria == (StopCriteria(stop_token_ids=(2, 9), token_limit=11),)
    assert executor.history_seeds == [
        RequestHistorySeeds(
            slots=(1,),
            prefix_lengths=(history_prefix,),
            tokens=(tuple(history_tokens),),
        )
    ]


class _RecordingEpd:
    """Records what the data plane hands the EPD publisher."""

    def __init__(self) -> None:
        self.published = []
        self.admissions = []
        self.rebuilt = []

    def publish(self, landed, *, admissions) -> None:
        self.published.extend(landed)
        self.admissions.append(list(admissions))

    def rebuild(self, requests) -> None:
        self.rebuilt.extend(requests)


def _admit_epd_request(plane: HostDataPlane) -> None:
    items = [
        MultimodalDataItem(modality=Modality.IMAGE, offsets=[(0, 1)]),
        MultimodalDataItem(modality=Modality.IMAGE, offsets=[(2, 3)]),
    ]
    params = _resolved("r1", temperature=0.0, max_new_tokens=4)
    frames = [
        zmq_wire.REQ_TYPE_ADD,
        *MsgpackEncoder().encode(
            TokenizedGenerateReqInput(
                rid="r1",
                input_ids=[1, 2, 3],
                sampling_params=params,
                stream=True,
                multimodal_inputs=MultimodalInputs(mm_items=items),
            )
        ),
    ]
    plane.admit([("r1", 1, msgspec.msgpack.encode(params), [], 8, frames)])


def test_epd_publish_and_rebuild_forward_each_requests_items():
    executor = _CpuExecutor(output_token_cumulative_probs=None)
    epd = _RecordingEpd()
    plane = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False),
        epd_publisher=epd,
    )
    _admit_epd_request(plane)

    landed = [(0, 3, 0, 2, 4), (1, None, 0, 0, 2)]
    plane.epd_publish([("r1", landed)])
    plane.epd_rebuild([("r1", [1, 0])])

    # Admission, the copy and the rebuild each settle the pending draft round
    # first, and forwards the request's own multimodal items in the order the
    # host gave.
    assert executor.settles == 3
    [(forwarded, published)] = epd.published
    assert [item.offsets for item in forwarded] == [[(0, 1)], [(2, 3)]]
    assert published == landed
    assert epd.admissions == [[1]]
    [(forwarded, indices)] = epd.rebuilt
    assert [item.offsets for item in forwarded] == [[(0, 1)], [(2, 3)]]
    assert indices == [1, 0]

    # A round in which nothing landed still settles the pending draft round:
    # skipping the empty call would leave a peer that did receive items in
    # that round waiting on collectives this rank never launches.
    plane.epd_publish([])
    assert executor.settles == 4
    assert len(epd.published) == 1
    assert epd.admissions == [[1], []]


def test_epd_batches_name_a_request_the_plane_holds():
    # A publish or rebuild for a request the plane does not hold is a
    # bookkeeping divergence; it names the request instead of raising a bare
    # lookup error that hides which batch was wrong.
    executor = _CpuExecutor(output_token_cumulative_probs=None)
    epd = _RecordingEpd()
    plane = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False),
        epd_publisher=epd,
    )
    with pytest.raises(RuntimeError, match="names request 'gone'"):
        plane.epd_publish([("gone", [(0, 3, 0, 2, 4)])])
    with pytest.raises(RuntimeError, match="names request 'gone'"):
        plane.epd_rebuild([("gone", [0])])
    assert not epd.published
    assert not epd.rebuilt


@pytest.mark.parametrize("cumulative_probs", [None, [0.875]])
def test_the_data_plane_hands_the_logprob_plan_to_the_forward(cumulative_probs):
    executor = _CpuExecutor(
        output_token_cumulative_probs=(
            torch.tensor(cumulative_probs) if cumulative_probs is not None else None
        )
    )
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    plane.admit([("r1", 1, msgspec.msgpack.encode(_resolved("r1")), [], 11, None)])

    token_ids = np.array([7, 300, 7], dtype="<i4").tobytes()
    pending = plane.execute(
        _plan_with_one_request("r1"),
        None,
        None,
        None,
        (([0], [2], [0], 2, [1, 2], token_ids), 1),
        None,
    )

    *_, logprobs, returned_cumulative_probs, request_ends, draft_bootstrap = (
        plane.complete(pending)
    )
    assert request_ends is None and draft_bootstrap is None
    if cumulative_probs is None:
        assert returned_cumulative_probs is None
    else:
        assert returned_cumulative_probs.tolist() == pytest.approx(cumulative_probs)
    ((plan, sampled_top_k),) = executor.logprob_plans
    assert plan == InputLogprobPlan(
        row_starts=(0,),
        counts=(2,),
        position_starts=(0,),
        top_k=2,
        token_id_counts=(1, 2),
        token_ids=token_ids,
    )
    assert sampled_top_k == 1
    input_logprobs, input_top, output_top, full_vocab_topk, input_token_ids = logprobs
    assert full_vocab_topk is None
    assert input_token_ids.tolist() == pytest.approx([-0.07, -3.0, -0.07])
    assert input_logprobs.tolist() == pytest.approx([0.0, -0.1])
    assert input_top[1].tolist() == [[0, 1], [1, 2]]
    assert tuple(column.tolist() for column in output_top) == ([[-10.0]], [[100]])


def _plan_with_one_request(rid: str):
    scheduler = _scheduler(max_batch_size=4)
    spec = RequestSpec()
    spec.request_id = rid
    spec.tokens = [1, 2, 3]
    spec.max_new_tokens = 8
    scheduler.submit_requests([spec])
    return scheduler.next_execution_plan()


def test_a_data_parallel_forward_carries_every_ranks_batch(executor):
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    plane.admit([("r1", 1, msgspec.msgpack.encode(_resolved("r1")), [], 11, None)])

    pending = plane.execute(
        _plan_with_one_request("r1"),
        ([3, 0], [1, 0], [1, 0], [], False),
        None,
        None,
        (None, 0),
        None,
    )

    assert plane.complete(pending)[0].tolist() == [100]
    (metadata,) = executor.dp_metadata
    assert not metadata.prompt_logprob_ranks
    assert metadata.global_num_tokens == [3, 0]
    assert metadata.global_forward_mode == [
        int(ForwardMode.EXTEND),
        int(ForwardMode.IDLE),
    ]
    assert not metadata.need_idle_forward
    assert executor.idle_forwards == []


def test_an_idle_data_parallel_rank_runs_an_idle_forward(executor):
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    plane.admit([("r1", 1, msgspec.msgpack.encode(_resolved("r1")), [], 11, None)])

    # This rank's plan has a batch, but the control plane decided it idles.
    assert (
        plane.execute(
            _plan_with_one_request("r1"),
            ([0, 6], [0, 2], [0, 0], [], True),
            None,
            None,
            None,
            None,
        )
        is None
    )

    assert executor.forwards == []
    (metadata,) = executor.idle_forwards
    assert metadata.need_idle_forward
    assert metadata.global_num_decodes == [0, 2]
    assert metadata.all_decode_or_idle


@contextlib.contextmanager
def _full_collections():
    """The generations collected in the block, by the hooks only: the automatic
    collector is off."""
    collections: list[int] = []

    def record(phase: str, info: dict) -> None:
        if phase == "stop":
            collections.append(info["generation"])

    gc.disable()
    gc.callbacks.append(record)
    try:
        yield collections
    finally:
        gc.callbacks.remove(record)
        gc.enable()


@pytest.mark.parametrize(
    "dp, collects",
    [
        (None, True),
        (([3, 0], [1, 0], [1, 0], [], False), True),
        # Idle ranks: another rank prefills, or all others only decode.
        (([0, 6], [0, 2], [0, 1], [], True), True),
        (([0, 6], [0, 2], [0, 0], [], True), False),
    ],
)
def test_every_rank_collects_in_the_round_where_any_rank_prefills(
    executor, monkeypatch, dp, collects
):
    monkeypatch.setattr(rust_host, "FULL_COLLECTION_INTERVAL", 1)
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    plane.admit([("r1", 1, msgspec.msgpack.encode(_resolved("r1")), [], 11, None)])
    plan = _plan_with_one_request("r1")
    with _full_collections() as collections:
        plane.execute(plan, dp, None, None, (None, 0), None)
    assert collections == ([2] if collects else [])


@pytest.mark.parametrize("prefills", [True, False])
def test_a_decode_round_collects_only_on_an_engine_without_prefills(
    executor, monkeypatch, prefills
):
    monkeypatch.setattr(rust_host, "FULL_COLLECTION_INTERVAL", 2)
    plane = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False),
        prefills=prefills,
    )
    plane.admit([("r1", 1, msgspec.msgpack.encode(_resolved("r1")), [], 11, None)])
    scheduler = _scheduler(max_batch_size=4)
    spec = RequestSpec()
    spec.request_id = "r1"
    spec.tokens = [1, 2, 3]
    spec.max_new_tokens = 8
    scheduler.submit_requests([spec])
    with _full_collections() as collections:
        # The prefill comes before a collection is due; the decode is due.
        plane.execute(
            scheduler.next_execution_plan(), None, None, None, (None, 0), None
        )
        result = ForwardEvent.ExtendResult()
        result.request_id = "r1"
        result.tokens = [100]
        events = ExecutionEvent()
        events.add_event(result)
        scheduler.advance(events)
        plan = scheduler.next_execution_plan()
        assert plan.forward[0].num_extends() == 0
        assert list(plan.forward[0].request_ids) == ["r1"]
        plane.execute(plan, None, None, None, (None, 0), None)
    assert collections == ([] if prefills else [2])


def test_a_paused_rank_collects_with_its_peers(executor, monkeypatch):
    """A paused rank counts its peers' decode rounds: at an interval of two, a
    decode makes the prefill that follows it the round of the collection."""
    monkeypatch.setattr(rust_host, "FULL_COLLECTION_INTERVAL", 2)
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    decode = ([0, 6], [0, 2], [0, 0], [])
    prefill = ([0, 6], [0, 2], [0, 1], [])
    with _full_collections() as collections:
        plane.idle_forward(decode)
        assert collections == []
        plane.idle_forward(prefill)
        assert collections == [2]
        # Due again after the second decode, but no peer prefills.
        plane.idle_forward(decode)
        plane.idle_forward(decode)
        assert collections == [2]


def test_frozen_rank_joins_prompt_scoring_for_an_active_peer(executor):
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    plane.idle_forward(([0, 6], [0, 1], [0, 1], [1]))
    (metadata,) = executor.idle_forwards
    assert metadata.prompt_logprob_ranks == {1}


def test_a_plan_without_a_batch_runs_no_forward(executor):
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    assert (
        plane.execute(
            _scheduler(max_batch_size=4).next_execution_plan(),
            None,
            None,
            None,
            None,
            None,
        )
        is None
    )
    assert executor.forwards == []


class _HostCache:
    """Stands in for the Host cache executor: its acknowledgments, landed."""

    def __init__(self, landed) -> None:
        self.landed = landed

    def poll_results(self) -> list:
        landed, self.landed = self.landed, []
        return landed


def test_the_data_plane_reports_cache_acknowledgments_in_landing_order(executor):
    snapshot = Cache.SnapshotDoneEvent()
    snapshot.op_id = 7
    write_back = Cache.WriteBackDoneEvent()
    write_back.op_id = 3
    landed = [snapshot, write_back, Cache.LoadBackDoneEvent(9)]
    host_cache = _HostCache(landed)
    plane = _data_plane(
        DeviceHandle(
            executor,
            host_cache_executor=host_cache,
            fence_l2_transfers_before_forward=False,
        )
    )
    assert plane.poll_cache_events() == [
        ("SnapshotDoneEvent", 7),
        ("WriteBackDoneEvent", 3),
        ("LoadBackDoneEvent", 9),
    ]
    assert plane.poll_cache_events() == []


def test_the_data_plane_leaves_a_plans_storage_operations_to_the_host(executor):
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    # The waiting request's probe: a storage operation, and no forward. The
    # host's L3 executor runs it; the data plane, without a Host cache
    # executor here, launches nothing.
    plan = storage_scheduler().next_execution_plan()
    assert [type(op).__name__ for op in plan.cache] == ["StorageQueryOp"]
    assert plane.execute(plan, None, None, None, None, None) is None


def test_a_released_request_is_forgotten(executor):
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    params = _resolved("r1")
    plane.admit([("r1", 1, msgspec.msgpack.encode(params), [], 10, None)])
    plane.release(["r1"])
    with pytest.raises(KeyError):
        plane.release(["r1"])


def test_a_forward_lands_once_and_counts_toward_a_profile_at_its_note(executor):
    """The commit waits on the copy event exactly once; the profiler counts
    the forward only when the forward thread runs its committed note."""
    profiled = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    )
    profiled.admit([("r1", 1, msgspec.msgpack.encode(_resolved("r1")), [], 11, None)])
    launched = profiled.execute(
        _plan_with_one_request("r1"), None, None, None, (None, 0), None
    )

    assert profiled.complete(launched)[0].tolist() == [100]
    assert launched.results.copy_event.waits == 1
    with pytest.raises(RuntimeError, match="exactly once"):
        profiled.complete(launched)
    assert profiled._profiler.forward_ct == 0
    profiled.note_committed(launched)
    assert profiled._profiler.forward_ct == 1


def test_a_result_without_a_copy_event_cannot_land():
    results = ModelExecutionResult(output_tokens=torch.tensor([7], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="copy_event is required"):
        results.sync()


def test_the_forward_thread_is_named_for_its_role(executor):
    data_plane = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    )
    names = []

    def forward_thread():
        data_plane.enter_forward_thread()
        names.append(threading.current_thread().name)

    thread = threading.Thread(target=forward_thread)
    thread.start()
    thread.join()
    assert names == ["tokenspeed::forward"]


def test_the_completion_thread_is_named_and_guarded_for_its_role(executor, monkeypatch):
    monkeypatch.setenv("TOKENSPEED_GUARD_CONTROL_PLANE", "1")
    data_plane = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    )

    def completion_thread():
        guard = data_plane.enter_completion_thread()
        try:
            assert threading.current_thread().name == "tokenspeed::complete"
            assert torch.ones(2, device="cpu").sum().item() == 2
            # Enter dispatch directly, before torch.empty initializes CUDA.
            with pytest.raises(RuntimeError, match="Principle 1"):
                torch.ops.aten.empty.memory_format([2], device=torch.device("cuda"))
        finally:
            guard.__exit__(None, None, None)

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(completion_thread).result()


def test_reused_external_id_binds_the_new_admissions_stops(executor):
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    scheduler = _scheduler(max_batch_size=1)
    for admission_id, prompt_length, limit, stops in [
        (41, 4, 6, [7]),
        (42, 10, 30, []),
    ]:
        params = _resolved("reused", max_new_tokens=limit - prompt_length)
        plane.admit(
            [
                (
                    "reused",
                    admission_id,
                    msgspec.msgpack.encode(params),
                    stops,
                    limit,
                    None,
                )
            ]
        )
        spec = RequestSpec()
        spec.request_id = "reused"
        spec.tokens = list(range(prompt_length))
        spec.max_new_tokens = limit - prompt_length
        scheduler.submit_requests([spec])
        plan = scheduler.next_execution_plan()
        assert list(plan.forward[0].request_pool_indices) == [1]
        pending = plane.execute(plan, None, None, None, (None, 0), None)
        assert pending is not None
        plane.complete(pending)
        assert int(executor.runtime_states.token_limits[1]) == limit
        assert executor.runtime_states.stop_token_ids[1, :1].tolist() == (stops or [-1])
        result = ForwardEvent.ExtendResult()
        result.request_id = "reused"
        result.tokens = [100]
        finish = ForwardEvent.Finish()
        finish.request_id = "reused"
        events = ExecutionEvent()
        events.add_event(result)
        events.add_event(finish)
        scheduler.advance(events)
        scheduler.next_execution_plan()
        assert scheduler.request_token_size("reused") == -1
        plane.release(["reused"])


def test_profiler_active_tracks_step_counts_delayed_start_and_stages(
    executor, tmp_path
):
    """``profiler_active`` stays false when idle, tracks delayed start and
    auto-stop, and preserves exact ``start_step`` counts after skipped steps."""
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    plane.admit([("r1", 1, msgspec.msgpack.encode(_resolved("r1")), [], 11, None)])
    assert not plane.profiler_active()

    # Five committed forwards were elided while profiling was off.
    plane.advance_profiler_steps(5)
    assert plane._profiler.forward_ct == 5
    assert not plane.profiler_active()

    # Delayed start at step 7 for 2 steps (activities=[] avoids CUPTI in CPU test).
    start_payload = zmq_wire.encode(
        ProfileReq(
            type=ProfileReqType.START_PROFILE,
            output_dir=str(tmp_path),
            start_step=7,
            num_steps=2,
            activities=[],
        )
    )
    ok, _ = plane.profile(start_payload)
    assert ok
    assert plane._profiler.profiler_start_forward_ct == 7
    assert plane._profiler.profiler_target_forward_ct == 9
    assert plane.profiler_active()

    launched = plane.execute(
        _plan_with_one_request("r1"), None, None, None, (None, 0), None
    )
    plane.complete(launched)
    # Step 6: still waiting for start_step == 7.
    plane.note_committed(launched)
    assert plane._profiler.forward_ct == 6
    assert plane.profiler_active()
    # Step 7: hits start_step == 7 (activities=[] keeps profile_in_progress False,
    # so once start_step is reached no further committed wakeups are needed).
    plane.note_committed(launched)
    assert plane._profiler.forward_ct == 7
    assert not plane.profiler_active()

    # note_committed_mode preserves ForwardMode accounting when the handle was dropped early.
    plane.note_committed_mode(0, 1)
    assert plane._profiler.forward_ct == 8

    # Active immediate profile with num_steps=2 stays active until auto-stop.
    plane._profiler.init_profiler()
    plane._profiler.profiler_output_dir = str(tmp_path)
    plane._profiler.profile_in_progress = True
    plane._profiler.profiler_activities = []
    plane._profiler.profiler_target_forward_ct = plane._profiler.forward_ct + 2
    assert plane.profiler_active()
    plane.note_committed(launched)
    assert plane.profiler_active()
    plane.note_committed(launched)
    assert not plane.profiler_active()

    # Stage-based profile stays active until both prefill and decode targets complete.
    plane._profiler.init_profiler()
    stage_payload = zmq_wire.encode(
        ProfileReq(
            type=ProfileReqType.START_PROFILE,
            output_dir=str(tmp_path),
            num_steps=1,
            activities=[],
            profile_by_stage=True,
        )
    )
    ok, _ = plane.profile(stage_payload)
    assert ok
    assert plane.profiler_active()
    # 2 extend forwards exhaust prefill (ct goes 0->1->2 > target 1).
    plane._profiler.note_forward(ForwardMode.EXTEND)
    plane._profiler.note_forward(ForwardMode.EXTEND)
    assert plane.profiler_active()
    # 2 decode forwards exhaust decode (ct goes 0->1->2 > target 1).
    plane._profiler.note_forward(ForwardMode.DECODE)
    assert plane.profiler_active()
    plane._profiler.note_forward(ForwardMode.DECODE)
    assert not plane.profiler_active()


def test_execute_reads_forward_op_vectors_once_and_invalidates_batch_cache(executor):
    """Steady-state decode reuses cached per-request metadata and avoids
    redundant nanobind vector reads, while admit/release invalidate the cache."""
    plane = _data_plane(DeviceHandle(executor, fence_l2_transfers_before_forward=False))
    params_v1 = _resolved("r1", temperature=0.0, max_new_tokens=8, stop_token_ids={9})
    plane.admit([("r1", 10, msgspec.msgpack.encode(params_v1), [9], 11, None)])

    class _CountingForwardOp:
        def __init__(self, wrapped):
            self._wrapped = wrapped
            self.request_ids_reads = 0
            self.pool_indices_reads = 0
            self.num_extends_calls = 0

        @property
        def request_ids(self):
            self.request_ids_reads += 1
            return list(self._wrapped.request_ids)

        @property
        def request_pool_indices(self):
            self.pool_indices_reads += 1
            return list(self._wrapped.request_pool_indices)

        def num_extends(self):
            self.num_extends_calls += 1
            return 0

        def __getattr__(self, name):
            return getattr(self._wrapped, name)

    class _PlanWrapper:
        def __init__(self, plan, wrapped_op):
            self._plan = plan
            self.forward = [wrapped_op]
            self.cache = []
            self.aborts = []

        def __getattr__(self, name):
            return getattr(self._plan, name)

    raw_plan = _plan_with_one_request("r1")
    for _ in range(2):
        op = _CountingForwardOp(raw_plan.forward[0])
        pending = plane.execute(
            _PlanWrapper(raw_plan, op), None, None, None, (None, 0), None
        )
        assert pending is not None
        assert pending.forward_mode == ForwardMode.DECODE
        # HostDataPlane.execute reads request_ids once (the stand-in executor
        # reads it twice more inside execute_forward_op).
        assert op.request_ids_reads == 3
        assert op.num_extends_calls == 1
        assert op.pool_indices_reads == 1  # only executor's bind_stop_criteria
        plane.complete(pending)

    # Attaching a grammar after a batch-cache hit must be picked up on the
    # next execute() without clearing the cached admission metadata.
    import ctypes

    freed_handles: list[int] = []
    free_cb = ctypes.PYFUNCTYPE(None, ctypes.c_uint64)(freed_handles.append)
    noop_u64 = ctypes.PYFUNCTYPE(ctypes.c_int32, ctypes.c_uint64)(lambda h: 0)
    noop_u64_i32 = ctypes.PYFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32)(
        lambda h, t: 0
    )
    noop_fill = ctypes.PYFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
    )(lambda *args: 0)
    noop_tree = ctypes.PYFUNCTYPE(
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int64,
        ctypes.c_size_t,
        ctypes.c_int64,
    )(lambda *args: 0)
    plane.set_grammar_entries(
        [
            ("is_terminated", ctypes.cast(noop_u64, ctypes.c_void_p).value),
            ("accept_token", ctypes.cast(noop_u64_i32, ctypes.c_void_p).value),
            ("rollback", ctypes.cast(noop_u64_i32, ctypes.c_void_p).value),
            ("fill_bitmask", ctypes.cast(noop_fill, ctypes.c_void_p).value),
            ("traverse_draft_tree", ctypes.cast(noop_tree, ctypes.c_void_p).value),
            ("free", ctypes.cast(free_cb, ctypes.c_void_p).value),
        ]
    )
    plane.attach_grammars([("r1", 77, [9])])
    op_grammar = _CountingForwardOp(raw_plan.forward[0])
    pending = plane.execute(
        _PlanWrapper(raw_plan, op_grammar), None, None, [True], (None, 0), None
    )
    assert pending is not None
    plane.complete(pending)
    assert executor.grammar_inputs[-1] is not None
    assert executor.grammar_inputs[-1].grammars[0].handle == 77
    assert executor.grammar_inputs[-1].advance_mask == [True]

    # Re-admitting the same rid with a new admission/params must invalidate the cache.
    plane.release(["r1"])
    assert freed_handles == [77]
    params_v2 = _resolved("r1", temperature=0.5, max_new_tokens=4, stop_token_ids={7})
    plane.admit([("r1", 20, msgspec.msgpack.encode(params_v2), [7], 15, None)])
    op_v2 = _CountingForwardOp(raw_plan.forward[0])
    pending = plane.execute(
        _PlanWrapper(raw_plan, op_v2), None, None, None, (None, 0), None
    )
    assert pending is not None
    plane.complete(pending)
    _, last_params, last_stops = executor.forwards[-1]
    assert last_params == [params_v2]
    assert last_stops == (StopCriteria(stop_token_ids=(7,), token_limit=15),)

    # Re-entering extend under deferred recurrent state clears any stale replay_slot.
    deferred_plane = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False),
        defer_recurrent_state=True,
    )
    deferred_plane.admit([("r1", 30, msgspec.msgpack.encode(params_v2), [7], 15, None)])
    deferred_plane._requests["r1"].replay_slot = 3
    extend_pending = deferred_plane.execute(raw_plan, None, None, None, (None, 0), None)
    assert extend_pending is not None
    deferred_plane.complete(extend_pending)
    assert deferred_plane._requests["r1"].replay_slot is None
