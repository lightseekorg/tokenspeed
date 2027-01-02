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
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import textwrap
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pipeline
import pytest
from pipeline import (
    STALE_PROCESS_PATTERNS,
    build_matrix,
    build_step_summary_lines,
    check_eval_score_threshold,
    check_perf_reference,
    configure_slurm_server_command,
    ensure_ready_port_available,
    extract_evalscope_score,
    extract_inspect_score,
    extract_perf_summary_rows,
    filter_stage_commands,
    format_perf_reference_markdown_table,
    format_perf_reference_table,
    get_excluded_runner_labels,
    get_jit_cache_env,
    get_runner_specific_env,
    get_stage_command_env,
    get_stage_commands,
    is_amd_runner,
    is_cpu_only_runner,
    is_gb200_runner,
    is_nvidia_arm_runner,
    parse_args,
    poll_readiness,
    resolve_score_threshold_for_runner,
    runner_matches_group,
    setup_runner,
    should_run_nvidia_gpu_cleanup,
    validate_task,
    wrap_command_with_log,
)


@pytest.mark.parametrize(
    ("runner", "actions", "eligible"),
    [
        (None, "true", False),  # First setup or teardown
        ("amd-mi350-8gpu", "true", False),
        ("gb200-4gpu", "true", False),
        ("b200-4gpu", "false", False),
        ("b200-4gpu", "true", True),
        ("b200v2-1gpu", "true", True),
    ],
)
def test_stale_grace_policy(runner, actions, eligible):
    assert (
        pipeline._can_shorten_stale_grace(runner, {"GITHUB_ACTIONS": actions})
        is eligible
    )


def test_stale_exit_unknown_when_no_probe(tmp_path):
    assert not pipeline._wait_for_stale_exit(
        ["missing"], {"PATH": str(tmp_path)}, tmp_path, time.monotonic() + 1
    )


def test_stale_exit_scan_diagnostic_is_not_an_empty_result(tmp_path):
    tool = tmp_path / "pgrep"
    tool.write_text("#!/bin/sh\necho 'cannot scan processes' >&2\nexit 1\n")
    tool.chmod(0o700)
    assert not pipeline._wait_for_stale_exit(
        ["missing"], {"PATH": str(tmp_path)}, tmp_path, time.monotonic() + 1
    )


@pytest.mark.parametrize(
    ("scan_status", "wait_status", "empty"),
    [
        (1, None, True),  # No targets, even on images without pidwait.
        (0, None, False),  # A target remains and pidwait is missing.
        (0, 0, False),  # A match remains after an exit notification.
    ],
)
def test_stale_exit_requires_empty_scan(tmp_path, scan_status, wait_status, empty):
    for name, status in (("pgrep", scan_status), ("pidwait", wait_status)):
        if status is not None:
            tool = tmp_path / name
            tool.write_text(f"#!/bin/sh\nexit {status}\n")
            tool.chmod(0o700)
    result = pipeline._wait_for_stale_exit(
        ["worker"], {"PATH": str(tmp_path)}, tmp_path, time.monotonic() + 1
    )
    assert result is empty


def test_stale_exit_stuck_probe_has_deadline(tmp_path):
    # A subprocess that never produces a scan result must not hold up cleanup.
    tool = tmp_path / "pgrep"
    tool.write_text("#!/bin/sh\nexec /bin/sleep 10\n")
    tool.chmod(0o700)
    start = time.monotonic()
    assert not pipeline._wait_for_stale_exit(
        ["missing"], {"PATH": str(tmp_path)}, tmp_path, start + 0.2
    )
    assert time.monotonic() - start < 2


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("pgrep"), reason="requires Linux procps"
)
def test_stale_exit_empty_and_invalid_patterns(tmp_path):
    deadline = time.monotonic() + 5
    assert pipeline._wait_for_stale_exit(
        [uuid.uuid4().hex], os.environ.copy(), tmp_path, deadline
    )
    assert not pipeline._wait_for_stale_exit(
        ["["], os.environ.copy(), tmp_path, deadline
    )


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("pidwait"),
    reason="requires Linux procps pidwait",
)
@pytest.mark.parametrize(("lifetime", "exited"), [(0.4, True), (15, False)])
def test_stale_exit_observes_live_process(tmp_path, lifetime, exited):
    marker = uuid.uuid4().hex
    with subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep({lifetime})", marker]
    ) as child:
        try:
            assert (
                pipeline._wait_for_stale_exit(
                    [uuid.uuid4().hex, marker],
                    os.environ.copy(),
                    tmp_path,
                    time.monotonic() + 2,
                )
                is exited
            )
        finally:
            if child.poll() is None:
                child.kill()


def test_stale_process_patterns_match_smg_router_proctitle():
    """`smg launch` rewrites its cmdline to `smg::router` via setproctitle;
    the cleanup list must still match after that, otherwise stale routers
    survive between runs and the next run hits port-bind conflicts."""
    sample_cmdlines = [
        "smg::router",
        "smg::router --worker-urls ipc:///tmp/smg-zmq/ts0.ipc",
    ]
    for cmdline in sample_cmdlines:
        assert any(
            re.search(pat, cmdline) for pat in STALE_PROCESS_PATTERNS
        ), f"no STALE_PROCESS_PATTERNS entry matched cmdline: {cmdline!r}"


def test_stale_process_patterns_match_existing_targets():
    cmdlines = [
        "/usr/bin/python /usr/local/bin/ts serve --model foo",
        "/usr/bin/python -m smg launch --worker-urls ipc:///tmp/smg-zmq/ts-serve-1234",
        "/usr/bin/python -m tokenspeed.runtime.entrypoints.engine --host 127.0.0.1",
        "/usr/bin/python /repo/test/runtime/run_ci_suite.py --device cuda",
    ]
    for cmdline in cmdlines:
        assert any(
            re.search(pat, cmdline) for pat in STALE_PROCESS_PATTERNS
        ), f"no STALE_PROCESS_PATTERNS entry matched cmdline: {cmdline!r}"


@pytest.mark.parametrize(
    "error",
    [
        pipeline.URLError("not ready"),
        ConnectionResetError("connection reset by peer"),
        TimeoutError("probe timed out"),
    ],
)
def test_poll_readiness_retries_transient_errors(monkeypatch, error):
    probe = Mock(side_effect=[error, nullcontext(SimpleNamespace(status=200))])
    monkeypatch.setattr(pipeline, "urlopen", probe)

    poll_readiness(
        {"url": "http://127.0.0.1:8000/readiness", "interval": 0, "timeout": 1},
        False,
        process=None,
        log_path=None,
    )

    assert probe.call_count == 2


def test_poll_readiness_fails_when_server_process_exits(monkeypatch, tmp_path):
    class ServerProcess:
        calls = 0

        def poll(self):
            self.calls += 1
            return None if self.calls == 1 else 7

    def unavailable(*_args, **_kwargs):
        raise pipeline.URLError("not ready")

    log = tmp_path / "server.log"
    log.write_text("first line\nfatal startup error\n")
    monkeypatch.setattr(pipeline, "urlopen", unavailable)

    with pytest.raises(RuntimeError, match="exit code 7") as exc_info:
        poll_readiness(
            {"url": "http://127.0.0.1:8000/readiness", "interval": 10},
            False,
            process=ServerProcess(),
            log_path=log,
        )
    assert "fatal startup error" in str(exc_info.value)


def test_server_log_wrapper_preserves_server_exit_code(tmp_path):
    command = wrap_command_with_log("exit 9", tmp_path / "server.log")
    assert "set -o pipefail" in command
    assert subprocess.run(command, shell=True).returncode == 9


def test_amd_runner_prefixes_cover_legacy_and_arc_labels():
    assert is_amd_runner("amd-mi35x-1gpu-test")
    assert is_amd_runner("amd-mi35x-4gpu-test")
    assert is_amd_runner("amd-mi350-1gpu")
    assert is_amd_runner("amd-mi350-8gpu")
    assert is_amd_runner("amd-mi355-1gpu-bench")
    assert is_amd_runner("amd-mi350-1gpu-bench")
    assert is_amd_runner("amd-mi350-4gpu-bench")
    assert is_amd_runner("amd-mi450-sim")
    assert is_amd_runner("amd-mi45x-cpu-test")
    assert not is_amd_runner("b200-1gpu")
    assert not is_amd_runner("gb200-4gpu-perf")


def test_cpu_only_runners_are_told_apart_from_gpu_pools():
    # The emulator lane holds no device, so the GPU reclaim run before every
    # other AMD task has nothing to reclaim there.
    assert is_cpu_only_runner("amd-mi45x-cpu-test")
    assert not is_cpu_only_runner("amd-mi350-1gpu")
    assert not is_cpu_only_runner("amd-mi355-1gpu-bench")


def test_cpu_only_amd_runner_skips_the_gpu_reclaim(capsys, tmp_path):
    pipeline.setup_runner(
        "amd-mi45x-cpu-test",
        {},
        tmp_path,
        dry_run=True,
        reuse_state=False,
        setup_mode="ci",
    )

    assert "cleanup_amd_gpu_state.sh" not in capsys.readouterr().out


def test_amd_gpu_runner_reclaims_stale_vram(capsys, tmp_path):
    pipeline.setup_runner(
        "amd-mi350-1gpu",
        {},
        tmp_path,
        dry_run=True,
        reuse_state=False,
        setup_mode="ci",
    )

    assert "cleanup_amd_gpu_state.sh" in capsys.readouterr().out


def test_ci_setup_only_refreshes_apt_when_ninja_is_missing(capsys, tmp_path):
    setup_runner("amd-mi350-4gpu", {}, tmp_path, dry_run=True)

    output = capsys.readouterr().out
    assert "if ! command -v ninja >/dev/null 2>&1; then" in output
    assert output.count("sudo apt-get -o Acquire::Retries=5 update -q") == 1
    assert "&& sudo apt-get install -y ninja-build; fi" in output


@pytest.mark.parametrize(
    ("declared", "effective"),
    [
        ("b200-1gpu", "gb300-1gpu"),
        ("gb200-4gpu-perf", "gb300-4gpu-perf"),
        ("slurm-gb200-4node-4gpu", "slurm-gb300-4node-4gpu"),
        ("gb300-4gpu", "gb300-4gpu"),
    ],
)
def test_gb300_runner_alias_preserves_logical_topology(declared, effective):
    assert pipeline.validate_gb300_runner_alias(declared, effective) == effective


@pytest.mark.parametrize(
    ("declared", "effective", "message"),
    [
        ("b200-4gpu", "gb300-1gpu", "GPU counts"),
        ("gb200-4gpu-perf", "gb300-4gpu", "suffixes"),
        ("slurm-gb200-4gpu", "gb300-4gpu", "slurm- prefix"),
        ("h200-4gpu", "gb300-4gpu", "b200"),
    ],
)
def test_gb300_runner_alias_rejects_semantic_changes(declared, effective, message):
    with pytest.raises(ValueError, match=message):
        pipeline.validate_gb300_runner_alias(declared, effective)


def test_runner_override_is_slurm_only():
    assert (
        pipeline.apply_slurm_runner_override("b200-4gpu", "gb300-4gpu", "slurm")
        == "gb300-4gpu"
    )
    with pytest.raises(ValueError, match="setup-mode"):
        pipeline.apply_slurm_runner_override("b200-4gpu", "gb300-4gpu", "ci")


def test_nvidia_runner_groups_split_arm_from_x86():
    assert is_nvidia_arm_runner("gb200-1gpu")
    assert is_nvidia_arm_runner("gb300-4gpu")
    assert not is_nvidia_arm_runner("b200-1gpu")
    assert not is_nvidia_arm_runner("amd-mi350-1gpu")

    assert runner_matches_group("gb200-1gpu", "nvidia")
    assert runner_matches_group("gb200-1gpu", "nvidia-arm")
    assert not runner_matches_group("gb200-1gpu", "nvidia-x86")
    assert runner_matches_group("gb300-4gpu", "nvidia")
    assert runner_matches_group("gb300-4gpu", "nvidia-arm")
    assert not runner_matches_group("gb300-4gpu", "nvidia-x86")
    assert runner_matches_group("slurm-b300-4gpu", "nvidia-arm")
    assert runner_matches_group("slurm-gb200-4node-4gpu", "nvidia-arm")
    assert runner_matches_group("slurm-gb300-4gpu", "nvidia-arm")
    assert not runner_matches_group("slurm-b300-4gpu", "nvidia-x86")
    assert not runner_matches_group("slurm-gb200-4node-4gpu", "nvidia-x86")
    assert pipeline.get_default_runner_env("slurm-b300-4gpu")["SM"] == "sm103"
    assert pipeline.uses_isolated_jit_cache("slurm-gb300-4gpu")
    assert runner_matches_group("b200-1gpu", "nvidia-x86")
    assert runner_matches_group("b300-4gpu", "nvidia-x86")
    assert not runner_matches_group("amd-mi350-1gpu", "nvidia-arm")
    assert not runner_matches_group("amd-mi350-1gpu", "nvidia-x86")


def test_nvidia_gpu_cleanup_runner_prefixes_cover_gb200_and_b300():
    assert is_gb200_runner("gb200-1gpu")
    assert is_gb200_runner("gb200-4gpu-perf")
    assert is_gb200_runner("slurm-gb200-4node-4gpu")
    assert not is_gb200_runner("b300-4gpu")
    assert not is_gb200_runner("gb300-4gpu")

    assert should_run_nvidia_gpu_cleanup("gb200-1gpu")
    assert should_run_nvidia_gpu_cleanup("gb200-4gpu-perf")
    assert should_run_nvidia_gpu_cleanup("b300-4gpu")
    assert not should_run_nvidia_gpu_cleanup("gb300-4gpu")
    assert not should_run_nvidia_gpu_cleanup("b200-4gpu")
    assert not should_run_nvidia_gpu_cleanup("h100-1gpu")
    assert not should_run_nvidia_gpu_cleanup("amd-mi350-2gpu")
    assert not should_run_nvidia_gpu_cleanup("amd-mi355-1gpu-bench")
    assert not should_run_nvidia_gpu_cleanup("amd-mi350-1gpu-bench")


def test_b200v2_setup_forces_all_apt_invocations_to_ipv4(tmp_path, capsys):
    setup_runner("b200v2-4gpu", {}, tmp_path, dry_run=True)

    output = capsys.readouterr().out
    assert (
        'Acquire::ForceIPv4 "true";'
        "' | sudo tee /etc/apt/apt.conf.d/99tokenspeed-force-ipv4"
    ) in output


def test_execute_cli_defaults_to_ci_setup_mode():
    args = parse_args(
        [
            "execute",
            "--config",
            "test/ci/eval/task.yaml",
            "--runner",
            "gb200-4gpu",
        ]
    )

    assert args.setup_mode == "ci"


def test_scan_cli_excludes_multi_node_tasks_by_default():
    args = parse_args(["scan"])

    assert args.runner_group == "all"
    assert args.multi_node == "exclude"


def test_execute_cli_accepts_slurm_setup_mode():
    args = parse_args(
        [
            "execute",
            "--config",
            "test/ci/eval/task.yaml",
            "--runner",
            "gb200-4gpu",
            "--setup-mode",
            "slurm",
        ]
    )

    assert args.setup_mode == "slurm"


def test_execute_cli_accepts_gb300_runner_override():
    args = parse_args(
        [
            "execute",
            "--config",
            "test/ci/eval/task.yaml",
            "--runner",
            "b200-4gpu",
            "--runner-override",
            "gb300-4gpu",
            "--setup-mode",
            "slurm",
        ]
    )

    assert args.runner == "b200-4gpu"
    assert args.runner_override == "gb300-4gpu"


def test_execute_cli_accepts_slurm_server_modes():
    serve = parse_args(
        [
            "execute",
            "--config",
            "test/ci/eval/task.yaml",
            "--runner",
            "slurm-gb200-4node-4gpu",
            "--setup-mode",
            "slurm",
            "--serve-only",
        ]
    )
    client = parse_args(
        [
            "execute",
            "--config",
            "test/ci/eval/task.yaml",
            "--runner",
            "slurm-gb200-4node-4gpu",
            "--setup-mode",
            "slurm",
            "--external-server",
        ]
    )

    assert serve.serve_only is True
    assert serve.external_server is False
    assert client.serve_only is False
    assert client.external_server is True


def test_multi_node_slurm_task_validation():
    task = {
        "api_version": "ci.tokenspeed.io/v1",
        "name": "multi-node",
        "type": "eval",
        "workflow_stage": "model-test",
        "triggers": ["slurm"],
        "runner": {"labels": ["slurm-gb200-4node-4gpu"]},
        "slurm": {"nodes": 4, "gpus_per_node": 4},
        "server": {
            "command": "ts serve --model example/model",
            "ready": {"url": "http://127.0.0.1:8000/readiness"},
        },
        "eval": {"command": "run eval"},
    }

    validate_task(task, Path("task.yaml"))

    task["triggers"] = ["per-commit"]
    validate_task(task, Path("task.yaml"))

    task["triggers"] = ["nightly"]
    validate_task(task, Path("task.yaml"))

    task["triggers"] = ["manual"]
    with pytest.raises(ValueError, match="exactly one"):
        validate_task(task, Path("task.yaml"))

    task["triggers"] = ["per-commit", "slurm"]
    with pytest.raises(ValueError, match="exactly one"):
        validate_task(task, Path("task.yaml"))


def test_slurm_server_modes_split_server_from_client(monkeypatch, tmp_path):
    task = {
        "name": "multi-node",
        "type": "eval",
        "runner": {"labels": ["slurm-gb200-4node-4gpu"]},
        "install": ["install project"],
        "server": {
            "command": "ts serve --model example/model",
            "ready": {"url": "http://127.0.0.1:8000/readiness"},
        },
        "eval": {
            "install": ["install eval"],
            "command": "run eval",
        },
    }

    class FakeProcessGroupManager:
        def __init__(self):
            self.commands = []

        def run(self, command, *, cwd, env, dry_run):
            self.commands.append(command)
            return {"returncode": 0, "output": ""}

        def start(self, *args, **kwargs):
            raise AssertionError("server modes must not start a managed server")

        def terminate_all(self, *, dry_run):
            pass

    monkeypatch.setattr(pipeline, "normalize_task", lambda path, root: task)
    monkeypatch.setattr(pipeline, "summarize_task_targets", lambda *_: {})
    monkeypatch.setattr(pipeline, "get_jit_cache_env", lambda *_: {})

    serve_manager = FakeProcessGroupManager()
    monkeypatch.setattr(
        pipeline,
        "setup_runner",
        lambda *args, **kwargs: (args[1], serve_manager),
    )
    assert (
        pipeline.execute_task(
            config="task.yaml",
            runner="slurm-gb200-4node-4gpu",
            work_dir=str(tmp_path),
            dry_run=False,
            print_plan=False,
            result_json=None,
            setup_mode="slurm",
            serve_only=True,
        )
        == 0
    )
    assert serve_manager.commands == [
        "install project",
        "ts serve --model example/model --engine-startup-timeout 7200",
    ]

    ready_calls = []
    monkeypatch.setattr(
        pipeline,
        "poll_readiness",
        lambda ready, dry_run, **kwargs: ready_calls.append((ready, dry_run)),
    )
    monkeypatch.setattr(
        pipeline,
        "ensure_ready_port_available",
        lambda *_: (_ for _ in ()).throw(
            AssertionError("external server mode must not check for a free port")
        ),
    )
    client_manager = FakeProcessGroupManager()
    monkeypatch.setattr(
        pipeline,
        "setup_runner",
        lambda *args, **kwargs: (args[1], client_manager),
    )
    assert (
        pipeline.execute_task(
            config="task.yaml",
            runner="slurm-gb200-4node-4gpu",
            work_dir=str(tmp_path),
            dry_run=False,
            print_plan=False,
            result_json=None,
            setup_mode="slurm",
            external_server=True,
        )
        == 0
    )
    assert client_manager.commands == ["install project", "install eval", "run eval"]
    assert ready_calls == [
        (
            {
                "url": "http://127.0.0.1:8000/readiness",
                "timeout": 7200,
            },
            False,
        )
    ]


def test_slurm_setup_is_scoped_to_job_id(monkeypatch, tmp_path):
    class FakeProcessGroupManager:
        def __init__(self, runner_id):
            self.runner_id = runner_id

    monkeypatch.setattr(pipeline, "ProcessGroupManager", FakeProcessGroupManager)
    original_env = {"SLURM_JOB_ID": "12345", "CI_VENV_PATH": "/shared/venv"}

    local_env, manager = setup_runner(
        "gb200-4gpu",
        original_env,
        tmp_path,
        dry_run=False,
        setup_mode="slurm",
    )

    assert manager.runner_id == "slurm-12345"
    assert local_env["CI_RUNNER_ID"] == "slurm-12345"
    assert local_env["CI_VENV_PATH"] == "/shared/venv"
    assert "CI_RUNNER_ID" not in original_env


def test_slurm_setup_isolates_overlapping_steps(monkeypatch, tmp_path):
    class FakeProcessGroupManager:
        def __init__(self, runner_id):
            self.runner_id = runner_id

    monkeypatch.setattr(pipeline, "ProcessGroupManager", FakeProcessGroupManager)

    local_env, manager = setup_runner(
        "slurm-gb200-4node-4gpu",
        {"SLURM_JOB_ID": "12345", "SLURM_STEP_ID": "7", "SLURM_PROCID": "3"},
        tmp_path,
        dry_run=False,
        setup_mode="slurm",
    )

    assert manager.runner_id == "slurm-12345-step-7-proc-3"
    assert local_env["CI_RUNNER_ID"] == manager.runner_id


def test_slurm_setup_requires_job_id(tmp_path):
    with pytest.raises(RuntimeError, match="SLURM_JOB_ID"):
        setup_runner(
            "gb200-4gpu",
            {},
            tmp_path,
            dry_run=False,
            setup_mode="slurm",
        )


def test_slurm_ready_port_check_rejects_an_existing_listener(monkeypatch):
    class ConnectedSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    calls = []

    def connect(address, timeout):
        calls.append((address, timeout))
        return ConnectedSocket()

    monkeypatch.setattr(pipeline.socket, "create_connection", connect)

    with pytest.raises(RuntimeError, match="already in use"):
        ensure_ready_port_available(
            {"url": "http://127.0.0.1:8123/readiness"}, dry_run=False
        )

    assert calls == [(("127.0.0.1", 8123), 0.5)]


def test_slurm_ready_port_check_accepts_an_unused_port(monkeypatch):
    def refuse_connection(address, timeout):
        raise ConnectionRefusedError

    monkeypatch.setattr(pipeline.socket, "create_connection", refuse_connection)

    ensure_ready_port_available(
        {"url": "http://127.0.0.1:8123/readiness"}, dry_run=False
    )


def test_skipping_top_level_install_keeps_eval_install():
    task = {
        "type": "eval",
        "install": ["install project"],
        "server": {
            "command": "serve",
            "ready": {"url": "http://127.0.0.1:8000/readiness"},
        },
        "eval": {
            "install": ["install eval dependencies"],
            "command": "run eval",
        },
    }

    stages = filter_stage_commands(
        get_stage_commands(task), only_stages=None, skip_stages={"install"}
    )

    assert [name for name, _ in stages] == ["server", "eval.install", "eval"]


@pytest.mark.parametrize("stage_name", ["eval.install", "perf.install"])
def test_eval_and_perf_install_use_dedicated_persistent_uv_cache(stage_name):
    env = {
        "UV_CACHE_DIR": "/work/.uv-cache",
        "EVALSCOPE_UV_CACHE_DIR": "/cache/uv/evalscope",
    }

    install_env = get_stage_command_env(stage_name, env)

    assert install_env is not env
    assert install_env["UV_CACHE_DIR"] == "/cache/uv/evalscope"
    assert get_stage_command_env("eval", env) is env
    assert env["UV_CACHE_DIR"] == "/work/.uv-cache"


def test_eval_install_keeps_job_uv_cache_without_persistent_cache():
    env = {"UV_CACHE_DIR": "/work/.uv-cache"}

    assert get_stage_command_env("eval.install", env) is env


def test_slurm_execution_only_cleans_its_process_group(monkeypatch, tmp_path):
    task = {
        "name": "slurm-unit-test",
        "type": "ut",
        "runner": {"labels": ["gb200-1gpu"]},
        "ut": {"commands": ["run test"]},
        "report": {"github_step_summary": True},
    }
    result_json = tmp_path / "result.json"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "missing" / "summary.md"))

    class FakeProcessGroupManager:
        terminated = False

        def run(self, command, *, cwd, env, dry_run):
            return {"returncode": 0, "output": ""}

        def terminate_all(self, *, dry_run):
            self.terminated = True

    manager = FakeProcessGroupManager()
    monkeypatch.setattr(pipeline, "normalize_task", lambda path, root: task)
    monkeypatch.setattr(
        pipeline,
        "setup_runner",
        lambda runner, env, cwd, dry_run, reuse_state, setup_mode: (env, manager),
    )

    def reject_global_cleanup(*args, **kwargs):
        raise AssertionError("Slurm mode must not run global runner cleanup")

    monkeypatch.setattr(pipeline, "cleanup_runner", reject_global_cleanup)

    return_code = pipeline.execute_task(
        config="task.yaml",
        runner="gb200-1gpu",
        work_dir=str(tmp_path),
        dry_run=False,
        print_plan=False,
        result_json=str(result_json),
        setup_mode="slurm",
    )

    assert return_code == 0
    assert manager.terminated is True
    assert result_json.exists()


def test_slurm_runner_override_keeps_task_env_and_uses_gb300_hardware(
    monkeypatch, tmp_path
):
    task = {
        "name": "aliased-unit-test",
        "type": "ut",
        "runner": {
            "labels": ["b200-1gpu"],
            "env": {"b200-1gpu": {"LOGICAL_RUNNER_ENV": "preserved"}},
        },
        "ut": {"commands": ["run test"]},
    }
    captured = {}

    class FakeProcessGroupManager:
        def run(self, command, *, cwd, env, dry_run):
            return {"returncode": 0, "output": ""}

        def terminate_all(self, *, dry_run):
            return None

    def capture_setup(runner, env, cwd, dry_run, reuse_state, setup_mode):
        captured.update(runner=runner, env=env.copy())
        return env, FakeProcessGroupManager()

    monkeypatch.setattr(pipeline, "normalize_task", lambda path, root: task)
    monkeypatch.setattr(pipeline, "setup_runner", capture_setup)

    assert (
        pipeline.execute_task(
            config="task.yaml",
            runner="b200-1gpu",
            runner_override="gb300-1gpu",
            work_dir=str(tmp_path),
            dry_run=False,
            print_plan=False,
            result_json=None,
            setup_mode="slurm",
        )
        == 0
    )
    assert captured["runner"] == "gb300-1gpu"
    assert captured["env"]["CI_RUNNER_LABEL"] == "gb300-1gpu"
    assert captured["env"]["SM"] == "sm103"
    assert captured["env"]["LOGICAL_RUNNER_ENV"] == "preserved"


@pytest.mark.parametrize(
    ("task_type", "inherited", "task_env", "expected"),
    [
        ("eval", None, {}, "error"),
        ("perf", None, {}, "error"),
        ("eval", None, {"TOKENSPEED_JIT_COMPILE_CHECK": "warn"}, "warn"),
        ("eval", "off", {}, "error"),
        ("perf", "off", {"TOKENSPEED_JIT_COMPILE_CHECK": "warn"}, "warn"),
        ("ut", None, {}, None),
        ("ut", "warn", {}, "warn"),
    ],
)
def test_b200v2_tasks_set_cache_and_jit_check_defaults(
    monkeypatch, tmp_path, task_type, inherited, task_env, expected
):
    cache_env = "TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR"
    monkeypatch.delenv(cache_env, raising=False)
    monkeypatch.delenv("CI_CACHE_ROOT", raising=False)
    monkeypatch.delenv("RUNNER_NAME", raising=False)
    cache_root = tmp_path / "persistent cache"
    monkeypatch.setenv("FLASHINFER_CACHE_DIR", str(cache_root / "flashinfer"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "ephemeral-home" / ".cache"))
    if inherited is None:
        monkeypatch.delenv("TOKENSPEED_JIT_COMPILE_CHECK", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_JIT_COMPILE_CHECK", inherited)
    task = {
        "name": "jit-check",
        "type": task_type,
        "runner": {"labels": ["b200v2-1gpu"]},
        "env": task_env,
        "ut": {"commands": ["run test"]},
    }
    env = _task_run_env(monkeypatch, tmp_path, task)
    assert env.get("TOKENSPEED_JIT_COMPILE_CHECK") == expected
    assert env[cache_env] == str(cache_root / "tokenspeed" / "flashinfer-autotune")


def _task_run_env(monkeypatch, tmp_path, task):
    """The environment ``execute_task`` sets up for ``task`` on a b200v2 runner."""
    captured = {}

    class FakeProcessGroupManager:
        def run(self, command, *, cwd, env, dry_run):
            return {"returncode": 0, "output": ""}

        def terminate_all(self, *, dry_run):
            return None

    def capture_setup(runner, env, cwd, dry_run, reuse_state, setup_mode):
        captured.update(env=env.copy())
        return env, FakeProcessGroupManager()

    monkeypatch.setattr(pipeline, "normalize_task", lambda path, root: task)
    monkeypatch.setattr(pipeline, "setup_runner", capture_setup)
    monkeypatch.setattr(pipeline, "get_stage_commands", lambda task: [])

    pipeline.execute_task(
        config="task.yaml",
        runner="b200v2-1gpu",
        runner_override=None,
        work_dir=str(tmp_path),
        dry_run=False,
        print_plan=False,
        result_json=None,
        setup_mode="ci",
    )
    return captured["env"]


@pytest.mark.parametrize(
    ("task_type", "inherited", "expected"),
    [
        ("eval", None, "error"),
        ("perf", None, "error"),
        ("eval", "warn", "error"),
        ("ut", None, None),
        ("ut", "warn", "warn"),
    ],
)
def test_serving_tasks_raise_on_data_plane_syncs(
    monkeypatch, tmp_path, task_type, inherited, expected
):
    if inherited is None:
        monkeypatch.delenv("TOKENSPEED_DATA_PLANE_SYNC_DEBUG", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_DATA_PLANE_SYNC_DEBUG", inherited)
    task = {
        "name": "sync-check",
        "type": task_type,
        "runner": {"labels": ["b200v2-1gpu"]},
        "env": {},
        "ut": {"commands": ["run test"]},
    }
    env = _task_run_env(monkeypatch, tmp_path, task)
    assert env.get("TOKENSPEED_DATA_PLANE_SYNC_DEBUG") == expected


@pytest.mark.parametrize(
    "extra",
    [
        "env:\n  TOKENSPEED_DATA_PLANE_SYNC_DEBUG: warn\n",
        "env:\n  TOKENSPEED_DATA_PLANE_SYNC_DEBUG: error\n",
    ],
)
def test_validate_task_rejects_a_task_setting_the_sync_check(tmp_path, extra):
    import yaml as _yaml

    path = _write_task_yaml(
        tmp_path, "task.yaml", _default_body("ut-a", ["b300-1gpu"], extra=extra)
    )
    with pytest.raises(ValueError, match="TOKENSPEED_DATA_PLANE_SYNC_DEBUG"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_a_runner_env_setting_the_sync_check():
    import yaml as _yaml

    task = _yaml.safe_load(_default_body("ut-a", ["b300-1gpu"]))
    task["runner"]["env"] = {"b300-1gpu": {"TOKENSPEED_DATA_PLANE_SYNC_DEBUG": "warn"}}
    with pytest.raises(ValueError, match=r"runner\.env\['b300-1gpu'\]"):
        validate_task(task, Path("task.yaml"))


def test_runner_specific_env_uses_original_label_after_b200_override(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_B200_RUNNER_LABEL", "b200v2")
    task = {
        "runner": {
            "labels": ["b200-2gpu"],
            "env": {
                "b200-2gpu": {
                    "GPT_OSS_EVAL_MODEL": "openai/gpt-oss-120b",
                },
            },
        },
    }

    assert get_runner_specific_env(task, "b200v2-2gpu") == {
        "GPT_OSS_EVAL_MODEL": "openai/gpt-oss-120b",
    }


def test_runner_specific_env_prefers_exact_label(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_B200_RUNNER_LABEL", "b200v2")
    task = {
        "runner": {
            "labels": ["b200-2gpu", "b200v2-2gpu"],
            "env": {
                "b200-2gpu": {"MODEL": "original"},
                "b200v2-2gpu": {"MODEL": "exact"},
            },
        },
    }

    assert get_runner_specific_env(task, "b200v2-2gpu") == {"MODEL": "exact"}


def test_excluded_runner_labels_parse_comma_separated_terms(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", " B300, mi355, ,")
    assert get_excluded_runner_labels() == ["b300", "mi355"]

    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", " , , ")
    assert get_excluded_runner_labels() == []

    monkeypatch.delenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS")
    assert get_excluded_runner_labels() == []


def test_extract_evalscope_score_from_pipe_table():
    report_table = """
| Model           | Dataset | Metric   | Subset  | Num | Score  | Cat.0   |
|-----------------|---------|----------|---------|-----|--------|---------|
| Kimi-K2.5-NVFP4 | aime25  | mean_acc | default | 30  | 0.9667 | default |
"""

    assert extract_evalscope_score(report_table) == 0.9667


def test_extract_evalscope_score_from_box_table():
    report_table = """
┌─────────────────┬───────────┬──────────┬──────────┬───────┬─────────┬─────────┐
│ Model           │ Dataset   │ Metric   │ Subset   │   Num │   Score │ Cat.0   │
├─────────────────┼───────────┼──────────┼──────────┼───────┼─────────┼─────────┤
│ Kimi-K2.5-NVFP4 │ aime25    │ mean_acc │ default  │    30 │  0.9667 │ default │
└─────────────────┴───────────┴──────────┴──────────┴───────┴─────────┴─────────┘
"""

    assert extract_evalscope_score(report_table) == 0.9667


def test_extract_evalscope_score_from_percentage_table():
    """evalscope 1.11 renames the metric and reports Score as a percentage."""
    report_table = """
┌─────────────────┬───────────┬────────────┬──────────┬───────┬─────────┬─────────┐
│ Model           │ Dataset   │ Metric     │ Subset   │   Num │   Score │ Cat.0   │
├─────────────────┼───────────┼────────────┼──────────┼───────┼─────────┼─────────┤
│ Kimi-K3         │ aime25    │ Accuracy ↑ │ default  │    30 │   93.3% │ default │
└─────────────────┴───────────┴────────────┴──────────┴───────┴─────────┴─────────┘
"""

    assert extract_evalscope_score(report_table) == pytest.approx(0.933)


def test_extract_evalscope_score_ignores_non_numeric_cells():
    report_table = """
| Model   | Dataset | Metric     | Subset  | Num | Score | Cat.0   |
|---------|---------|------------|---------|-----|-------|---------|
| Kimi-K3 | aime25  | Accuracy ↑ | default | 30  | n/a   | default |
"""

    assert extract_evalscope_score(report_table) is None


def test_extract_inspect_score_from_accuracy_summary():
    output = """
ocrbench_scorer
accuracy         0.890
stderr           0.010
"""

    assert extract_inspect_score(output) == 0.89


PERF_CSV_FIXTURE = """\
some unrelated log line
config,Conc.,Latency (tps/user),Throughput (tps/gpu),Approx Cache Hit,Decoded Tok/Iter
attn_tp4_moe_tp4,1,40.0,2500.0,82.5,3.1
attn_tp4_moe_tp4,2,38.0,4500.0,82.5,3.1
attn_tp4_moe_tp4,4,35.0,8000.0,82.5,3.1
attn_tp4_moe_tp4,8,32.0,14000.0,82.5,3.1
attn_tp4_moe_tp4,16,30.0,24000.0,82.5,3.1

2026-05-08 12:00:00 - root - INFO - done
"""


@pytest.mark.parametrize(
    "throughput_metric", ["Throughput (tps/gpu)", "Output Throughput (tok/min/gpu)"]
)
def test_extract_perf_summary_rows_parses_csv_block(throughput_metric):
    output = PERF_CSV_FIXTURE.replace("Throughput (tps/gpu)", throughput_metric)
    rows = extract_perf_summary_rows(output)
    assert rows is not None
    assert len(rows) == 5
    assert rows[0]["Conc."] == "1"
    assert rows[-1]["Latency (tps/user)"] == "30.0"
    assert rows[-1][throughput_metric] == "24000.0"


def test_extract_perf_summary_rows_returns_none_when_missing():
    assert extract_perf_summary_rows("nothing relevant here") is None


@pytest.mark.parametrize(
    "invalid_values",
    [{}, {"Output Throughput (tok/s)": "nan"}, {"Failed Requests": 1}],
)
def test_qwen_output_throughput_is_reported_per_minute_per_gpu(
    tmp_path, invalid_values
):
    run_dir = tmp_path / "attn_tp4_moe_ep4" / "parallel_1"
    run_dir.mkdir(parents=True)
    (run_dir / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "Concurrency": 1,
                "TPOT (ms)": 10.0,
                "Total Throughput (tok/s)": 4000.0,
                "Output Throughput (tok/s)": 120.0,
                "KV Cache Hit Rate (%)": 0.0,
                "Failed Requests": 0,
                **invalid_values,
            }
        ),
        encoding="utf-8",
    )
    collector = runpy.run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "agentic_benchmark/Qwen3.8-Flash-Next/tokenspeed/collect_outputs.py"
        )
    )

    if invalid_values:
        with pytest.raises(ValueError):
            collector["collect"](
                tmp_path, expected_concurrencies=[1], config="attn_tp4_moe_ep4"
            )
        return

    rows = collector["collect"](
        tmp_path, expected_concurrencies=[1], config="attn_tp4_moe_ep4"
    )

    assert rows[0]["Output Throughput (tok/min/gpu)"] == 1800.0


def _command_results_with(rows):
    return [{"perf_summary_rows": rows}]


@pytest.mark.parametrize(
    "throughput_metric", ["Throughput (tps/gpu)", "Output Throughput (tok/min/gpu)"]
)
def test_check_perf_reference_passes_when_actual_meets_floor(throughput_metric):
    output = PERF_CSV_FIXTURE.replace("Throughput (tps/gpu)", throughput_metric)
    rows = extract_perf_summary_rows(output)
    task = {
        "perf_threshold": 0.9,
        "perf_reference": {16: [33.0, 26000.0]},
    }
    result = check_perf_reference(task, _command_results_with(rows), ["perf"])
    assert result is not None
    assert result["passed"] is True
    assert result["failures"] == []
    assert result["checks"][0][throughput_metric]["actual"] == 24000.0
    for formatter in (
        format_perf_reference_table,
        format_perf_reference_markdown_table,
    ):
        assert "24000.00" in "\n".join(formatter(result["checks"]))


@pytest.mark.parametrize(
    "throughput_metric", ["Throughput (tps/gpu)", "Output Throughput (tok/min/gpu)"]
)
def test_check_perf_reference_fails_when_metric_below_floor(throughput_metric):
    output = PERF_CSV_FIXTURE.replace("Throughput (tps/gpu)", throughput_metric)
    rows = extract_perf_summary_rows(output)
    task = {
        "perf_threshold": 0.9,
        "perf_reference": {16: [33.0, 30000.0]},
    }
    result = check_perf_reference(task, _command_results_with(rows), ["perf"])
    assert result is not None
    assert result["passed"] is False
    assert any(throughput_metric in failure for failure in result["failures"])


def test_check_perf_reference_reports_missing_row():
    rows = extract_perf_summary_rows(PERF_CSV_FIXTURE)
    task = {"perf_reference": {64: [10.0, 100.0]}}
    result = check_perf_reference(task, _command_results_with(rows), ["perf"])
    assert result is not None
    assert result["passed"] is False
    assert any("no matching row" in f for f in result["failures"])


def test_check_perf_reference_skips_when_perf_stage_not_run():
    rows = extract_perf_summary_rows(PERF_CSV_FIXTURE)
    task = {"perf_reference": {16: [40.0, 26000.0]}}
    assert check_perf_reference(task, _command_results_with(rows), ["server"]) is None


def test_check_perf_reference_returns_none_when_unconfigured():
    assert check_perf_reference({}, [], ["perf"]) is None


def test_check_perf_reference_raises_when_no_rows_found():
    task = {"perf_reference": {16: [40.0, 26000.0]}}
    with pytest.raises(ValueError, match="no perf summary rows"):
        check_perf_reference(task, [], ["perf"])


def test_check_perf_reference_raises_on_malformed_pair():
    rows = extract_perf_summary_rows(PERF_CSV_FIXTURE)
    task = {"perf_reference": {16: [40.0]}}
    with pytest.raises(ValueError, match=r"\[tps_user, throughput_per_gpu\]"):
        check_perf_reference(task, _command_results_with(rows), ["perf"])


def _base_result(**extras):
    base = {
        "ok": True,
        "task": "perf-task",
        "runner": "b200-4gpu",
        "executed_stages": ["server", "perf.install", "perf"],
        "targets": {},
        "command_results": [],
    }
    base.update(extras)
    return base


def test_step_summary_includes_perf_reference_pass():
    rows = extract_perf_summary_rows(PERF_CSV_FIXTURE)
    task = {
        "perf_threshold": 0.9,
        "perf_reference": {16: [33.0, 26000.0]},
    }
    check = check_perf_reference(task, _command_results_with(rows), ["perf"])
    summary = "\n".join(
        build_step_summary_lines(_base_result(perf_reference_check=check))
    )
    assert "- Perf reference: `pass`" in summary
    assert "threshold `0.9`" in summary
    assert "1 concurrency levels" in summary


def test_step_summary_includes_perf_reference_failures():
    rows = extract_perf_summary_rows(PERF_CSV_FIXTURE)
    task = {
        "perf_threshold": 0.9,
        "perf_reference": {16: [40.0, 26000.0]},
    }
    check = check_perf_reference(task, _command_results_with(rows), ["perf"])
    summary = "\n".join(
        build_step_summary_lines(_base_result(perf_reference_check=check))
    )
    assert "- Perf reference: `fail`" in summary
    assert "Latency (tps/user)" in summary


def test_step_summary_omits_perf_reference_when_unconfigured():
    summary = "\n".join(build_step_summary_lines(_base_result()))
    assert "Perf reference" not in summary


def test_step_summary_write_failure_is_non_fatal(monkeypatch, tmp_path, capsys):
    missing = tmp_path / "missing" / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(missing))

    pipeline.write_detailed_step_summary(_base_result())

    assert "warning: could not write GitHub step summary" in capsys.readouterr().err


def test_resolve_score_threshold_passes_through_scalar():
    assert resolve_score_threshold_for_runner(0.7, "b200-2gpu") == 0.7


def test_resolve_score_threshold_passes_through_range_list():
    assert resolve_score_threshold_for_runner([0.6, 0.8], "b200-2gpu") == [0.6, 0.8]


def test_resolve_score_threshold_picks_per_runner_value():
    threshold = {"b200-2gpu": 0.7, "amd-mi350-2gpu": 0.69}
    assert resolve_score_threshold_for_runner(threshold, "b200-2gpu") == 0.7
    assert resolve_score_threshold_for_runner(threshold, "amd-mi350-2gpu") == 0.69


def test_resolve_score_threshold_returns_none_for_unknown_runner():
    threshold = {"b200-2gpu": 0.7}
    assert resolve_score_threshold_for_runner(threshold, "h100-2gpu") is None


def _eval_command_results(score):
    return [{"stage": "eval", "evalscope_score": score}]


def test_check_eval_score_threshold_uses_per_runner_mapping_pass():
    task = {
        "score_threshold": {
            "b200-2gpu": 0.7,
            "amd-mi350-2gpu": 0.69,
        }
    }
    check = check_eval_score_threshold(
        task, _eval_command_results(0.695), ["eval"], "amd-mi350-2gpu"
    )
    assert check is not None
    assert check["passed"] is True
    assert check["min"] == 0.69


def test_check_eval_score_threshold_uses_per_runner_mapping_fail():
    task = {
        "score_threshold": {
            "b200-2gpu": 0.7,
            "amd-mi350-2gpu": 0.69,
        }
    }
    check = check_eval_score_threshold(
        task, _eval_command_results(0.695), ["eval"], "b200-2gpu"
    )
    assert check is not None
    assert check["passed"] is False
    assert check["min"] == 0.7


def test_check_eval_score_threshold_skips_runner_without_mapping_entry():
    task = {"score_threshold": {"b200-2gpu": 0.7}}
    assert (
        check_eval_score_threshold(
            task, _eval_command_results(0.5), ["eval"], "h100-2gpu"
        )
        is None
    )


def test_check_eval_score_threshold_still_supports_scalar():
    task = {"score_threshold": 0.7}
    check = check_eval_score_threshold(
        task, _eval_command_results(0.71), ["eval"], "b200-2gpu"
    )
    assert check is not None
    assert check["passed"] is True
    assert check["min"] == 0.7


def test_check_eval_score_threshold_supports_inspect_score():
    task = {"score_threshold": 0.89}
    results = [{"stage": "eval", "inspect_score": 0.891}]
    check = check_eval_score_threshold(task, results, ["eval"], "b200-2gpu")

    assert check is not None
    assert check["passed"] is True
    assert check["score"] == 0.891


def test_check_eval_score_threshold_ignores_non_eval_inspect_score():
    task = {"score_threshold": 0.89}
    results = [
        {"stage": "eval.install", "inspect_score": 0.99},
        {"stage": "eval", "inspect_score": 0.891},
    ]
    check = check_eval_score_threshold(task, results, ["eval"], "b200-2gpu")

    assert check is not None
    assert check["score"] == 0.891


def _write_task_yaml(tmp_path: Path, filename: str, body: str) -> Path:
    path = tmp_path / filename
    path.write_text(textwrap.dedent(body).lstrip())
    return path


_DEFAULT_BODY_TEMPLATE = """\
api_version: ci.tokenspeed.io/v1
name: {name}
type: ut
workflow_stage: unit-test
triggers:
  - per-commit
runner:
  labels:
{labels}
"""


def _default_body(name: str, labels: list[str], extra: str = "") -> str:
    label_block = "\n".join(f"    - {label}" for label in labels)
    body = _DEFAULT_BODY_TEMPLATE.format(name=name, labels=label_block)
    if extra:
        body += extra
    return body


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        (None, ["a", "a", "b"]),
        ("", ["a", "a", "b"]),
        ("test/ci/a.yaml\n", ["a", "a"]),
        ("test/ci/old.yaml\ntest/ci/a.yaml\n", ["a", "a"]),
        ("test/ci/deleted.yaml\n", []),
        ("test/ci/a.yaml\npython/model.py\n", ["a", "a", "b"]),
        ("test/ci/a.yaml\n.github/workflows/a.yaml\n", ["a", "a", "b"]),
        ("test/ci/a.yaml\n test/ci/b.yaml\n", ["a", "a", "b"]),
        ("test/ci/a.yaml\ntest/ci/b.yaml \n", ["a", "a", "b"]),
        ("\n".join(f"test/ci/{i}.yaml" for i in range(300)), ["a", "a", "b"]),
    ],
)
def test_scan_filters_task_yaml_only_changes(
    changed, expected, tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    for name, labels in [("a", ["b200-4gpu", "gb200-4gpu"]), ("b", ["b200-4gpu"])]:
        _write_task_yaml(root, f"{name}.yaml", _default_body(name, labels))
    argv = ["scan", "--repo-root", str(tmp_path)]
    if changed is not None:
        changed_file = tmp_path / "changed.txt"
        changed_file.write_text(changed)
        argv += ["--changed-files", str(changed_file)]
    assert pipeline.main(argv) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert [entry["name"] for entry in matrix["include"]] == expected


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ("tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json\n", ["bench"]),
        (
            "tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json\n"
            "test/ci/ut.yaml\n",
            ["bench", "ut"],
        ),
        (
            "tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json\n"
            "tokenspeed-kernel/python/tokenspeed_kernel/benchmark/harness.py\n",
            ["bench", "ut"],
        ),
    ],
)
def test_scan_runs_only_kernel_benchmarks_for_suite_only_changes(
    changed, expected, tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    _write_task_yaml(root, "ut.yaml", _default_body("ut", ["amd-mi350-1gpu"]))
    bench = _default_body("bench", ["amd-mi350-1gpu-bench"])
    bench = bench.replace("type: ut", "type: perf").replace(
        "workflow_stage: unit-test", "workflow_stage: kernel-benchmark"
    )
    _write_task_yaml(root, "bench.yaml", bench + "perf:\n  command: true\n")
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text(changed)
    argv = ["scan", "--repo-root", str(tmp_path), "--changed-files", str(changed_file)]
    assert pipeline.main(argv) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert [entry["name"] for entry in matrix["include"]] == expected


@pytest.mark.parametrize(
    ("changed", "trigger", "expected"),
    [
        ("python/tokenspeed/runtime/a.py\n", "per-commit", ["other"]),
        (
            "python/tokenspeed/runtime/a.py\ntest/runtime/test_a.py\ndocs/a.md\n",
            "per-commit",
            ["other"],
        ),
        ("python/tokenspeed/data.json\n", "per-commit", ["other"]),
        (
            "python/tokenspeed/runtime/a.py\ntokenspeed-kernel/python/a.py\n",
            "per-commit",
            ["kernel", "other"],
        ),
        ("python/tokenspeed_extra/a.py\n", "per-commit", ["kernel", "other"]),
        (
            "python/tokenspeed/runtime/a.py\ntest/ci_system/pipeline.py\n",
            "per-commit",
            ["kernel", "other"],
        ),
        ("python/tokenspeed/runtime/a.py\n", "post-submit", ["kernel", "other"]),
        (
            "\n".join(f"python/tokenspeed/runtime/{i}.py" for i in range(300)),
            "per-commit",
            ["kernel", "other"],
        ),
    ],
)
def test_scan_drops_tasks_whose_ignored_paths_cover_every_change(
    changed, trigger, expected, tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    ignored = "ignore_changes:\n  - python/tokenspeed\n  - test/runtime\n"
    _write_task_yaml(
        root, "kernel.yaml", _default_body("kernel", ["b200-1gpu"], ignored)
    )
    _write_task_yaml(root, "other.yaml", _default_body("other", ["b200-1gpu"]))
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text(changed)
    argv = ["scan", "--repo-root", str(tmp_path), "--trigger", trigger]
    argv += ["--changed-files", str(changed_file)]
    assert pipeline.main(argv) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert [entry["name"] for entry in matrix["include"]] == expected


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ("python/tokenspeed/runtime/a.py\n", ["kernel", "other"]),
        (
            "python/tokenspeed/runtime/a.py\ntokenspeed-kernel/python/a.py\n",
            ["bench", "kernel", "other"],
        ),
    ],
)
def test_post_submit_scan_drops_kernel_benchmarks_whose_ignored_paths_cover_every_change(
    changed, expected, tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    ignored = "ignore_changes:\n  - python/tokenspeed\n  - test/runtime\n"
    bench = _default_body("bench", ["b200-1gpu"], ignored)
    bench = bench.replace("type: ut", "type: perf").replace(
        "workflow_stage: unit-test", "workflow_stage: kernel-benchmark"
    )
    _write_task_yaml(root, "bench.yaml", bench + "perf:\n  command: true\n")
    _write_task_yaml(
        root, "kernel.yaml", _default_body("kernel", ["b200-1gpu"], ignored)
    )
    _write_task_yaml(root, "other.yaml", _default_body("other", ["b200-1gpu"]))
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text(changed)
    argv = ["scan", "--repo-root", str(tmp_path), "--trigger", "post-submit"]
    argv += ["--changed-files", str(changed_file)]
    assert pipeline.main(argv) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert [entry["name"] for entry in matrix["include"]] == expected


@pytest.mark.parametrize(
    ("trigger", "changed", "expected"),
    [
        (
            "per-commit",
            "tokenspeed-kernel/python/a.py\n python/tokenspeed/b.py\n",
            {"kernel": "tokenspeed-kernel/python/a.py\npython/tokenspeed/b.py"},
        ),
        ("post-submit", "tokenspeed-kernel/python/a.py\n", {"kernel": None}),
        (
            "per-commit",
            "\n".join(f"tokenspeed-kernel/python/{i}.py" for i in range(300)),
            {"kernel": None},
        ),
    ],
)
def test_scan_hands_changed_paths_only_to_tasks_that_ask(
    trigger, changed, expected, tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    opt_in = "changed_paths: true\n"
    _write_task_yaml(
        root, "kernel.yaml", _default_body("kernel", ["b200-1gpu"], opt_in)
    )
    _write_task_yaml(root, "other.yaml", _default_body("other", ["b200-1gpu"]))
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text(changed)
    argv = ["scan", "--repo-root", str(tmp_path), "--trigger", trigger]
    argv += ["--changed-files", str(changed_file)]
    assert pipeline.main(argv) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert {
        entry["name"]: entry.get("changed_paths") for entry in matrix["include"]
    } == {**expected, "other": None}


def test_scan_full_tests_request_skips_every_narrowing(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    narrowed = "ignore_changes:\n  - python/tokenspeed\nchanged_paths: true\n"
    _write_task_yaml(
        root, "kernel.yaml", _default_body("kernel", ["b200-1gpu"], narrowed)
    )
    _write_task_yaml(root, "other.yaml", _default_body("other", ["b200-1gpu"]))
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text("python/tokenspeed/runtime/a.py\n")
    argv = ["scan", "--repo-root", str(tmp_path), "--trigger", "per-commit"]
    argv += ["--changed-files", str(changed_file), "--full-tests"]
    assert pipeline.main(argv) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert [
        (entry["name"], entry.get("changed_paths")) for entry in matrix["include"]
    ] == [("kernel", None), ("other", None)]


_RUN_SUITE = (
    "python3 test/runtime/run_ci_suite.py --device cuda --max-parallel-files 1 --suite"
)
_RUNTIME_FILES = {
    "test/runtime/test_long.py": 'register_cuda_ci(est_time=100, suite="runtime-1gpu")\n',
    "test/runtime/test_short.py": 'register_cuda_ci(est_time=10, suite="runtime-1gpu")\n',
    "test/runtime/test_pair.py": (
        'register_cuda_ci(est_time=10, suite="runtime-2gpu", '
        'disabled_on_runners=["h100-*"])\n'
    ),
    "test/runtime/test_pair_anywhere.py": (
        'register_cuda_ci(est_time=10, suite="runtime-2gpu")\n'
    ),
    "test/runtime/helper.py": "",
}
# name: (runner labels, ut commands, changed_paths)
_SUITE_TASKS = {
    "part-i": (
        ["h100-1gpu"],
        [f"{_RUN_SUITE} runtime-1gpu --auto-partition-id 0 --auto-partition-size 2"],
        True,
    ),
    "part-ii": (
        ["h100-1gpu"],
        [f"{_RUN_SUITE} runtime-1gpu --auto-partition-id 1 --auto-partition-size 2"],
        True,
    ),
    "pair": (["h100-2gpu", "gb200-2gpu"], [f"{_RUN_SUITE} runtime-2gpu"], True),
    # The scan cannot tell what the second command runs.
    "cli": (
        ["h100-1gpu"],
        [f"{_RUN_SUITE} runtime-2gpu", "python3 -m pytest test/cli"],
        True,
    ),
    "chained": (["h100-1gpu"], [f"{_RUN_SUITE} runtime-2gpu && echo done"], True),
    # Without the changed paths the task runs the whole suite.
    "unnarrowed": (["h100-1gpu"], [f"{_RUN_SUITE} runtime-2gpu"], False),
}


def _write_suite_repo(tmp_path: Path, tasks: dict) -> list[str]:
    """Write the runtime test files and ``tasks``; return the scan arguments."""
    for name, text in _RUNTIME_FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    for name, (labels, commands, changed_paths) in tasks.items():
        extra = "changed_paths: true\n" if changed_paths else ""
        extra += "ut:\n  commands:\n"
        extra += "".join(f"    - {command}\n" for command in commands)
        _write_task_yaml(root, f"{name}.yaml", _default_body(name, labels, extra))
    argv = ["scan", "--repo-root", str(tmp_path), "--trigger", "per-commit"]
    return argv + ["--changed-files", str(tmp_path / "changed.txt")]


@pytest.mark.parametrize(
    ("changed", "dropped"),
    [
        # No runtime test can see a kernel test or Markdown.
        (
            "tokenspeed-kernel/test/ops/test_x.py\nREADME.md\n",
            {
                ("part-i", "h100-1gpu"),
                ("part-ii", "h100-1gpu"),
                ("pair", "h100-2gpu"),
                ("pair", "gb200-2gpu"),
            },
        ),
        # The partitions split the files the changes reach: one fills the first.
        (
            "test/runtime/test_short.py\n",
            {("part-ii", "h100-1gpu"), ("pair", "h100-2gpu"), ("pair", "gb200-2gpu")},
        ),
        # The changed file is disabled on the H100 runner.
        (
            "test/runtime/test_pair.py\n",
            {("part-i", "h100-1gpu"), ("part-ii", "h100-1gpu"), ("pair", "h100-2gpu")},
        ),
        # A helper or a runtime source can reach any test.
        ("test/runtime/helper.py\n", set()),
        ("python/tokenspeed/runtime/engine.py\n", set()),
    ],
)
def test_scan_drops_runtime_suite_tasks_that_run_no_test(
    changed, dropped, tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    argv = _write_suite_repo(tmp_path, _SUITE_TASKS)
    (tmp_path / "changed.txt").write_text(changed)
    assert pipeline.main(argv) == 0
    matrix = json.loads(capsys.readouterr().out)
    every = {
        (name, label)
        for name, (labels, _, _) in _SUITE_TASKS.items()
        for label in labels
    }
    assert {(e["name"], e["runner"]) for e in matrix["include"]} == every - dropped


def test_scan_rejects_runtime_suite_arguments_the_task_would_reject(
    tmp_path, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    command = f"{_RUN_SUITE} runtime-1gpu --auto-partition-id 2 --auto-partition-size 2"
    argv = _write_suite_repo(tmp_path, {"bad": (["h100-1gpu"], [command], True)})
    (tmp_path / "changed.txt").write_text("test/runtime/test_short.py\n")
    with pytest.raises(SystemExit):
        pipeline.main(argv)


def test_validate_task_rejects_a_non_boolean_changed_paths(tmp_path):
    body = _default_body("ut-a", ["b300-1gpu"], extra="changed_paths: yes please\n")
    path = _write_task_yaml(tmp_path, "bad.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"changed_paths must be a boolean"):
        validate_task(_yaml.safe_load(path.read_text()), path)


_MODELS = "python/tokenspeed/runtime/models"
_MODEL_FILES = {
    f"{_MODELS}/alpha.py": "EntryClass = Alpha\n",
    # A helper only the alpha task lists.
    f"{_MODELS}/alpha_vision.py": "",
    f"{_MODELS}/beta.py": "EntryClass = [Beta]\n",
    f"{_MODELS}/gamma.py": "EntryClass = Gamma\n",
    # A draft model, shared by every target it can serve.
    f"{_MODELS}/gamma_nextn.py": "EntryClass = [GammaNextN]\n",
    f"{_MODELS}/utils.py": "",
    f"{_MODELS}/base/layer.py": "",
}


@pytest.mark.parametrize(
    ("changed", "trigger", "expected"),
    [
        (f"{_MODELS}/beta.py\n", "per-commit", ["beta", "other"]),
        (f"{_MODELS}/alpha_vision.py\n", "per-commit", ["alpha", "other"]),
        (f"{_MODELS}/gamma.py\n", "per-commit", ["other"]),
        (
            f"{_MODELS}/gamma.py\ntest/runtime/test_a.py\ntokenspeed-kernel/test/t.py\n"
            "docs/a.md\n",
            "per-commit",
            ["other"],
        ),
        (f"{_MODELS}/utils.py\n", "per-commit", ["alpha", "beta", "other"]),
        (f"{_MODELS}/gamma_nextn.py\n", "per-commit", ["alpha", "beta", "other"]),
        (f"{_MODELS}/base/layer.py\n", "per-commit", ["alpha", "beta", "other"]),
        (f"{_MODELS}/deleted.py\n", "per-commit", ["alpha", "beta", "other"]),
        (
            f"{_MODELS}/gamma.py\npython/tokenspeed/runtime/layers/a.py\n",
            "per-commit",
            ["alpha", "beta", "other"],
        ),
        (f"{_MODELS}/gamma.py\n", "post-submit", ["alpha", "beta", "other"]),
    ],
)
def test_scan_drops_model_tasks_for_other_models_changes(
    changed, trigger, expected, tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    for name, text in _MODEL_FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    for name, sources in [("alpha", ["alpha", "alpha_vision"]), ("beta", ["beta"])]:
        listed = "".join(f"  - {_MODELS}/{source}.py\n" for source in sources)
        _write_task_yaml(
            root, f"{name}.yaml", _model_task_body(name, f"model_sources:\n{listed}")
        )
    _write_task_yaml(root, "other.yaml", _default_body("other", ["b200-1gpu"]))
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text(changed)
    argv = ["scan", "--repo-root", str(tmp_path), "--trigger", trigger]
    argv += ["--changed-files", str(changed_file)]
    assert pipeline.main(argv) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert [entry["name"] for entry in matrix["include"]] == expected


@pytest.mark.parametrize(
    ("task_type", "stage", "valid"),
    [
        ("eval", "model-test", True),
        ("eval", "unit-test", False),
        ("ut", "model-test", False),
    ],
)
def test_task_type_must_match_its_workflow_stage(tmp_path, task_type, stage, valid):
    body = _default_body("task", ["amd-mi355-1gpu"]).replace(
        "type: ut", f"type: {task_type}"
    )
    body = body.replace("workflow_stage: unit-test", f"workflow_stage: {stage}")
    path = _write_task_yaml(tmp_path, "task.yaml", body)
    if valid:
        assert pipeline.normalize_task(path, tmp_path)["workflow_stage"] == stage
    else:
        with pytest.raises(ValueError, match="incompatible with workflow_stage"):
            pipeline.normalize_task(path, tmp_path)


def test_eval_task_without_a_server_runs_only_its_command():
    task = {
        "type": "eval",
        "install": ["install deps"],
        "eval": {"command": "check serving"},
    }
    assert pipeline.get_stage_commands(task) == [
        ("install", ["install deps"]),
        ("eval", ["check serving"]),
    ]


def _model_task_body(name: str, extra: str) -> str:
    body = _default_body(name, ["b200-1gpu"], extra)
    body = body.replace("type: ut", "type: perf")
    body = body.replace("workflow_stage: unit-test", "workflow_stage: model-test")
    return body + "perf:\n  command: true\n"


def test_scan_keeps_a_model_unit_test_task_for_test_changes(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    monkeypatch.delenv(pipeline.B200_RUNNER_LABEL_ENV, raising=False)
    for name, text in _MODEL_FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    listed = f"model_sources:\n  - {_MODELS}/alpha.py\n"
    runs = (
        "ut:\n  commands:\n"
        "    - pytest test/runtime/test_alpha_pd.py::TestPD -v\n"
        "    - pytest 'test/runtime/distributed/'\n"
    )
    _write_task_yaml(root, "ut.yaml", _default_body("ut", ["b200-1gpu"], listed + runs))
    _write_task_yaml(root, "eval.yaml", _model_task_body("eval", listed))
    for changed, expected in [
        # The unit-test task runs these tests; the eval never reads tests.
        ("test/runtime/test_alpha_pd.py\n", ["ut"]),
        ("test/runtime/distributed/test_beta_pd.py\n", ["ut"]),
        ("test/runtime/pd_helpers.py\n", ["ut"]),
        ("test/runtime/test_alpha_pd_extra.py\n", []),
        ("test/runtime/distributed_extra/test_x.py\n", []),
    ]:
        changed_file = tmp_path / "changed.txt"
        changed_file.write_text(changed)
        argv = ["scan", "--repo-root", str(tmp_path), "--trigger", "per-commit"]
        argv += ["--changed-files", str(changed_file)]
        assert pipeline.main(argv) == 0
        matrix = json.loads(capsys.readouterr().out)
        assert [entry["name"] for entry in matrix["include"]] == expected


@pytest.mark.parametrize(
    "gamma_import",
    [
        "from tokenspeed.runtime.models.gamma import Gamma",
        "from tokenspeed.runtime.models import gamma",
        "from .gamma import Gamma",
        "from . import gamma",
    ],
)
def test_scan_fails_when_a_listed_module_imports_an_unlisted_model(
    tmp_path, monkeypatch, gamma_import
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    for name, text in _MODEL_FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    (tmp_path / _MODELS / "alpha.py").write_text(
        "def build():\n"
        f"    {gamma_import}\n"
        "    from tokenspeed.runtime.models import utils\n"
        "EntryClass = Alpha\n"
    )
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    listed = f"model_sources:\n  - {_MODELS}/alpha.py\n"
    _write_task_yaml(root, "eval.yaml", _model_task_body("eval", listed))
    # gamma.py defines EntryClass; the shared utils.py need not be listed.
    with pytest.raises(
        ValueError, match=r"imports \['python/tokenspeed/runtime/models/gamma.py'\]"
    ):
        pipeline.main(["scan", "--repo-root", str(tmp_path)])


def test_scan_fails_on_a_missing_model_source(tmp_path, monkeypatch):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    root = tmp_path / "test/ci"
    root.mkdir(parents=True)
    listed = f"model_sources:\n  - {_MODELS}/renamed.py\n"
    _write_task_yaml(root, "eval.yaml", _default_body("eval", ["b200-1gpu"], listed))
    with pytest.raises(ValueError, match="model_sources do not exist"):
        pipeline.main(["scan", "--repo-root", str(tmp_path)])


@pytest.mark.parametrize(
    "sources",
    [
        "[]",
        f"{_MODELS}/alpha.py",
        f"[{_MODELS}/base/layer.py]",
        "[python/tokenspeed/runtime/layers/a.py]",
    ],
)
def test_validate_task_rejects_malformed_model_sources(tmp_path, sources):
    body = _default_body("ut-a", ["b300-1gpu"], extra=f"model_sources: {sources}\n")
    path = _write_task_yaml(tmp_path, "bad.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"model_sources must be"):
        validate_task(_yaml.safe_load(path.read_text()), path)


@pytest.mark.parametrize(
    "module",
    ["gamma_nextn", "llama_eagle3", "dflash2", "minimax_m3_dspark", "dspark2"],
)
def test_validate_task_rejects_speculative_model_sources(tmp_path, module):
    body = _default_body(
        "ut-a", ["b300-1gpu"], extra=f"model_sources: [{_MODELS}/{module}.py]\n"
    )
    path = _write_task_yaml(tmp_path, "bad.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"speculative-decoding modules"):
        validate_task(_yaml.safe_load(path.read_text()), path)


@pytest.mark.parametrize(
    "prefixes", ["[]", "python/tokenspeed", "['']", "[python/tokenspeed/]"]
)
def test_validate_task_rejects_malformed_ignore_changes(tmp_path, prefixes):
    body = _default_body("ut-a", ["b300-1gpu"], extra=f"ignore_changes: {prefixes}\n")
    path = _write_task_yaml(tmp_path, "bad.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"ignore_changes must be"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_accepts_known_priorities(tmp_path):
    for priority in ("low", "normal", "high"):
        body = _default_body("ut-a", ["b300-1gpu"], extra=f"priority: {priority}\n")
        path = _write_task_yaml(tmp_path, f"{priority}.yaml", body)
        import yaml as _yaml

        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_unknown_priority(tmp_path):
    body = _default_body("ut-a", ["b300-1gpu"], extra="priority: urgent\n")
    path = _write_task_yaml(tmp_path, "bad.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"priority must be one of"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_accepts_boolean_optional(tmp_path):
    body = _default_body("ut-a", ["b300-1gpu"], extra="optional: true\n")
    path = _write_task_yaml(tmp_path, "optional.yaml", body)
    import yaml as _yaml

    validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_non_boolean_optional(tmp_path):
    body = _default_body("ut-a", ["b300-1gpu"], extra="optional: flaky\n")
    path = _write_task_yaml(tmp_path, "bad-optional.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"optional must be a boolean"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_accepts_per_label_optional_dict(tmp_path):
    body = _default_body(
        "ut-a",
        ["b300-1gpu", "h100-1gpu"],
        extra="optional:\n  b300-1gpu: true\n",
    )
    path = _write_task_yaml(tmp_path, "per-label-optional.yaml", body)
    import yaml as _yaml

    validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_per_label_optional_with_unknown_label(tmp_path):
    body = _default_body(
        "ut-a",
        ["b300-1gpu"],
        extra="optional:\n  h100-1gpu: true\n",
    )
    path = _write_task_yaml(tmp_path, "unknown-optional.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"optional contains unknown labels"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_per_label_optional_with_non_boolean_value(tmp_path):
    body = _default_body(
        "ut-a",
        ["b300-1gpu"],
        extra="optional:\n  b300-1gpu: flaky\n",
    )
    path = _write_task_yaml(tmp_path, "bad-optional-value.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"optional values must be booleans"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_accepts_retries_on_eval(tmp_path):
    body = _default_body("eval-a", ["b200-4gpu"], extra="retries: 1\n")
    body = body.replace(
        "type: ut\nworkflow_stage: unit-test\n",
        "type: eval\nworkflow_stage: model-test\n",
    )
    path = _write_task_yaml(tmp_path, "eval-retries.yaml", body)
    import yaml as _yaml

    validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_retries_on_ut(tmp_path):
    body = _default_body("ut-a", ["b300-1gpu"], extra="retries: 1\n")
    path = _write_task_yaml(tmp_path, "ut-retries.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"retries is only supported"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_negative_retries(tmp_path):
    body = _default_body("eval-a", ["b200-4gpu"], extra="retries: -1\n")
    body = body.replace(
        "type: ut\nworkflow_stage: unit-test\n",
        "type: eval\nworkflow_stage: model-test\n",
    )
    path = _write_task_yaml(tmp_path, "neg-retries.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"retries must be a non-negative integer"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_execute_task_retries_eval_after_command_failure(monkeypatch, tmp_path):
    task = {
        "name": "eval-retry",
        "type": "eval",
        "retries": 1,
        "runner": {"labels": ["b200v2-1gpu"]},
        "server": {
            "command": "serve",
            "ready": {"url": "http://127.0.0.1:8000/readiness"},
        },
        "eval": {"command": "run eval"},
    }
    result_json = tmp_path / "result.json"
    eval_calls = {"n": 0}
    server_starts = {"n": 0}

    monkeypatch.setattr(pipeline, "normalize_task", lambda path, root: task)
    monkeypatch.setattr(pipeline, "summarize_task_targets", lambda *_: {})
    monkeypatch.setattr(
        pipeline,
        "setup_runner",
        lambda runner, env, cwd, dry_run, reuse_state, setup_mode: (env, None),
    )
    monkeypatch.setattr(pipeline, "cleanup_runner", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "poll_readiness", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "kill_ready_port_listener", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "summarize_command_output", lambda *a, **k: {})
    monkeypatch.setattr(pipeline, "summarize_eval_accept_rate", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "check_eval_score_threshold", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "stop_server", lambda *a, **k: None)

    def fake_start_server(*args, **kwargs):
        server_starts["n"] += 1
        return object()

    def fake_shell_run(command, **kwargs):
        if command == "run eval":
            eval_calls["n"] += 1
            if eval_calls["n"] == 1:
                raise RuntimeError("command failed with exit code 1: run eval")
            return {"command": command, "returncode": 0, "output": "ok"}
        return {"command": command, "returncode": 0, "output": ""}

    monkeypatch.setattr(pipeline, "start_server", fake_start_server)
    monkeypatch.setattr(pipeline, "shell_run", fake_shell_run)

    return_code = pipeline.execute_task(
        config="task.yaml",
        runner="b200v2-1gpu",
        work_dir=str(tmp_path),
        dry_run=False,
        print_plan=False,
        result_json=str(result_json),
    )

    assert return_code == 0
    assert eval_calls["n"] == 2
    assert server_starts["n"] == 2
    assert result_json.exists()


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        (
            "npu",
            [
                "tokenspeed-npu-arm64-1npu",
                "tokenspeed-npu-arm64-2npu",
                "tokenspeed-npu-arm64-4npu",
                "tokenspeed-npu-arm64-8npu",
            ],
        ),
        ("amd-mi350", ["amd-mi350-1gpu"]),
        ("amd-mi450", ["amd-mi450-1gpu", "amd-mi45x-cpu-test"]),
        ("amd", ["amd-mi350-1gpu", "amd-mi450-1gpu", "amd-mi45x-cpu-test"]),
        ("nvidia", ["h100-1gpu", "gb300-1gpu"]),
        ("nvidia-arm", ["gb300-1gpu"]),
        ("nvidia-x86", ["h100-1gpu"]),
    ],
)
def test_build_matrix_keeps_npu_separate_from_gpu_groups(
    tmp_path, monkeypatch, group, expected
):
    monkeypatch.delenv(pipeline.EXCLUDED_RUNNER_LABELS_ENV, raising=False)
    _write_task_yaml(
        tmp_path,
        "vendors.yaml",
        _default_body(
            "ut-vendors",
            [
                "tokenspeed-npu-arm64-1npu",
                "tokenspeed-npu-arm64-2npu",
                "tokenspeed-npu-arm64-4npu",
                "tokenspeed-npu-arm64-8npu",
                "amd-mi350-1gpu",
                "amd-mi450-1gpu",
                "amd-mi45x-cpu-test",
                "h100-1gpu",
                "gb300-1gpu",
            ],
        ),
    )
    args = parse_args(["scan", "--runner-group", group])
    matrix = build_matrix(
        tmp_path, tmp_path, trigger="per-commit", runner_group=args.runner_group
    )

    assert [entry["runner"] for entry in matrix["include"]] == expected


def test_build_matrix_default_priority_preserves_existing_order(tmp_path):
    # Two tasks; both omit `priority`. Order must match the existing
    # behaviour: alphabetical by file path, then label order from the yaml.
    _write_task_yaml(
        tmp_path,
        "a-first.yaml",
        _default_body("ut-a", ["b300-1gpu", "h100-1gpu"]),
    )
    _write_task_yaml(
        tmp_path,
        "b-second.yaml",
        _default_body("ut-b", ["b200-1gpu"]),
    )
    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")
    assert [(e["name"], e["runner"]) for e in matrix["include"]] == [
        ("ut-a", "b300-1gpu"),
        ("ut-a", "h100-1gpu"),
        ("ut-b", "b200-1gpu"),
    ]
    assert all(e["priority"] == "normal" for e in matrix["include"])
    assert all(e["optional"] is False for e in matrix["include"])


def test_build_matrix_post_submit_also_selects_per_commit_tasks(tmp_path):
    _write_task_yaml(tmp_path, "a.yaml", _default_body("pr", ["b200-1gpu"]))
    _write_task_yaml(
        tmp_path,
        "b.yaml",
        _default_body("push", ["b200-1gpu"]).replace("per-commit", "post-submit"),
    )

    def names(trigger):
        matrix = build_matrix(tmp_path, tmp_path, trigger=trigger)
        return [entry["name"] for entry in matrix["include"]]

    assert names("per-commit") == ["pr"]
    assert names("post-submit") == ["pr", "push"]


def test_build_matrix_selects_kernel_benchmark_stage(tmp_path):
    _write_task_yaml(
        tmp_path,
        "kernel-benchmark.yaml",
        """
        api_version: ci.tokenspeed.io/v1
        name: kernel-benchmark
        type: perf
        workflow_stage: kernel-benchmark
        triggers: [per-commit]
        runner:
          labels: [amd-mi355-1gpu-bench]
        perf:
          command: run benchmark
        """,
    )
    _write_task_yaml(
        tmp_path,
        "model.yaml",
        """
        api_version: ci.tokenspeed.io/v1
        name: model
        type: perf
        workflow_stage: model-test
        triggers: [per-commit]
        runner:
          labels: [amd-mi355-1gpu-bench]
        perf:
          command: run model
        """,
    )

    matrix = build_matrix(
        tmp_path,
        tmp_path,
        trigger="per-commit",
        runner_group="amd-mi350",
        workflow_stage="kernel-benchmark",
    )

    assert [entry["name"] for entry in matrix["include"]] == ["kernel-benchmark"]
    assert matrix["include"][0]["workflow_stage"] == "kernel-benchmark"


def test_build_matrix_can_select_or_exclude_multi_node_tasks(tmp_path):
    _write_task_yaml(
        tmp_path,
        "single.yaml",
        _default_body("single", ["gb300-4gpu"]),
    )
    _write_task_yaml(
        tmp_path,
        "multi.yaml",
        """
        api_version: ci.tokenspeed.io/v1
        name: multi
        type: eval
        workflow_stage: model-test
        triggers: [per-commit]
        runner:
          labels: [slurm-b300-4gpu]
        slurm:
          nodes: 2
          gpus_per_node: 4
        server:
          command: ts serve example/model
          ready:
            url: http://127.0.0.1:8000/readiness
        eval:
          command: run eval
        """,
    )

    only = build_matrix(
        tmp_path,
        tmp_path,
        trigger="per-commit",
        runner_group="nvidia-arm",
        multi_node="only",
    )
    excluded = build_matrix(
        tmp_path,
        tmp_path,
        trigger="per-commit",
        runner_group="nvidia-arm",
        multi_node="exclude",
    )
    default = build_matrix(
        tmp_path,
        tmp_path,
        trigger="per-commit",
        runner_group="nvidia-arm",
    )

    assert [entry["name"] for entry in only["include"]] == ["multi"]
    assert [entry["name"] for entry in excluded["include"]] == ["single"]
    assert default == excluded
    assert build_matrix(
        tmp_path,
        tmp_path,
        trigger="per-commit",
        runner_group="nvidia-x86",
    ) == {"include": []}
    assert build_matrix(
        tmp_path,
        tmp_path,
        trigger="per-commit",
        runner_group="amd-mi350",
    ) == {"include": []}


def test_build_matrix_excludes_runner_label_substrings_case_insensitively(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", " B300, mi355, ,")
    _write_task_yaml(
        tmp_path,
        "mixed.yaml",
        _default_body(
            "mixed",
            [
                "b300-1gpu",
                "gb300-4gpu",
                "amd-mi355-1gpu-bench",
                "h100-1gpu",
            ],
        ),
    )

    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")

    assert [entry["runner"] for entry in matrix["include"]] == ["h100-1gpu"]


def test_build_matrix_excludes_resolved_runner_label(monkeypatch, tmp_path):
    monkeypatch.setenv("TOKENSPEED_B200_RUNNER_LABEL", "blackwell")
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "blackwell")
    _write_task_yaml(
        tmp_path,
        "mixed.yaml",
        _default_body("mixed", ["b200-1gpu", "h100-1gpu"]),
    )

    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")

    assert [entry["runner"] for entry in matrix["include"]] == ["h100-1gpu"]


def test_build_matrix_empty_exclusion_restores_all_runners(monkeypatch, tmp_path):
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", " , , ")
    _write_task_yaml(
        tmp_path,
        "mixed.yaml",
        _default_body(
            "mixed",
            ["b300-1gpu", "amd-mi355-1gpu-bench"],
        ),
    )

    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")

    assert [entry["runner"] for entry in matrix["include"]] == [
        "b300-1gpu",
        "amd-mi355-1gpu-bench",
    ]


def test_build_matrix_all_excluded_returns_empty_include(monkeypatch, tmp_path):
    monkeypatch.setenv("TOKENSPEED_CI_EXCLUDED_RUNNER_LABELS", "gpu")
    _write_task_yaml(
        tmp_path,
        "mixed.yaml",
        _default_body(
            "mixed",
            ["b300-1gpu", "amd-mi355-1gpu-bench"],
        ),
    )

    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")

    assert matrix == {"include": []}


def test_build_matrix_sorts_high_priority_before_low(tmp_path):
    # b300-4gpu evals are marked `high`, the b300-1gpu unit-test stays
    # default (normal). After the sort the heavy 4gpu jobs land at the
    # head of the include list and GitHub Actions dispatches them first.
    _write_task_yaml(
        tmp_path,
        "eval-heavy.yaml",
        _default_body("eval-heavy", ["b300-4gpu"], extra="priority: high\n"),
    )
    _write_task_yaml(
        tmp_path,
        "ut-kernel.yaml",
        _default_body("ut-kernel", ["b300-1gpu"]),
    )
    _write_task_yaml(
        tmp_path,
        "ut-flaky.yaml",
        _default_body("ut-flaky", ["b300-1gpu"], extra="priority: low\n"),
    )
    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")
    assert [e["name"] for e in matrix["include"]] == [
        "eval-heavy",
        "ut-kernel",
        "ut-flaky",
    ]


def test_validate_task_accepts_per_label_priority_dict(tmp_path):
    body = _default_body(
        "ut-a",
        ["b300-1gpu", "h100-1gpu"],
        extra="priority:\n  b300-1gpu: low\n",
    )
    path = _write_task_yaml(tmp_path, "per-label.yaml", body)
    import yaml as _yaml

    validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_per_label_priority_with_unknown_label(tmp_path):
    body = _default_body(
        "ut-a",
        ["b300-1gpu"],
        extra="priority:\n  h100-1gpu: low\n",
    )
    path = _write_task_yaml(tmp_path, "unknown.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"priority contains unknown labels"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_validate_task_rejects_per_label_priority_with_unknown_value(tmp_path):
    body = _default_body(
        "ut-a",
        ["b300-1gpu"],
        extra="priority:\n  b300-1gpu: urgent\n",
    )
    path = _write_task_yaml(tmp_path, "bad-value.yaml", body)
    import yaml as _yaml

    with pytest.raises(ValueError, match=r"priority values must each be one of"):
        validate_task(_yaml.safe_load(path.read_text()), path)


def test_build_matrix_per_label_priority_only_affects_listed_label(tmp_path):
    # `priority: { b300-1gpu: low }` lowers only the b300-1gpu instance.
    # The same task running on h100-1gpu / b200-1gpu stays at default
    # `normal`, so the heavy 4gpu eval still leads, then both default
    # labels of the kernel ut, then the b300-1gpu kernel ut last.
    _write_task_yaml(
        tmp_path,
        "eval-heavy.yaml",
        _default_body("eval-heavy", ["b300-4gpu"]),
    )
    _write_task_yaml(
        tmp_path,
        "ut-kernel.yaml",
        _default_body(
            "ut-kernel",
            ["h100-1gpu", "b300-1gpu", "b200-1gpu"],
            extra="priority:\n  b300-1gpu: low\n",
        ),
    )
    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")
    assert [(e["name"], e["runner"], e["priority"]) for e in matrix["include"]] == [
        ("eval-heavy", "b300-4gpu", "normal"),
        ("ut-kernel", "h100-1gpu", "normal"),
        ("ut-kernel", "b200-1gpu", "normal"),
        ("ut-kernel", "b300-1gpu", "low"),
    ]


def test_build_matrix_per_label_optional_only_affects_listed_label(tmp_path):
    _write_task_yaml(
        tmp_path,
        "ut-kernel.yaml",
        _default_body(
            "ut-kernel",
            ["h100-1gpu", "amd-mi355-1gpu-bench"],
            extra="optional:\n  amd-mi355-1gpu-bench: true\n",
        ),
    )
    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")
    assert [(e["runner"], e["optional"]) for e in matrix["include"]] == [
        ("h100-1gpu", False),
        ("amd-mi355-1gpu-bench", True),
    ]


def test_build_matrix_splits_nvidia_arm_from_x86(tmp_path):
    _write_task_yaml(
        tmp_path,
        "mixed-nvidia.yaml",
        _default_body("mixed-nvidia", ["h100-1gpu", "b200-1gpu", "gb200-1gpu"]),
    )

    x86_matrix = build_matrix(
        tmp_path,
        tmp_path,
        trigger="per-commit",
        runner_group="nvidia-x86",
    )
    arm_matrix = build_matrix(
        tmp_path,
        tmp_path,
        trigger="per-commit",
        runner_group="nvidia-arm",
    )

    assert [entry["runner"] for entry in x86_matrix["include"]] == [
        "h100-1gpu",
        "b200-1gpu",
    ]
    assert [entry["runner"] for entry in arm_matrix["include"]] == [
        "gb200-1gpu",
    ]


def test_build_matrix_sort_is_stable_within_priority(tmp_path):
    # Same priority across both files: alphabetical file order plus
    # within-file label order must be preserved.
    _write_task_yaml(
        tmp_path,
        "a.yaml",
        _default_body("a", ["b300-4gpu", "b200-4gpu"], extra="priority: high\n"),
    )
    _write_task_yaml(
        tmp_path,
        "b.yaml",
        _default_body("b", ["gb200-4gpu"], extra="priority: high\n"),
    )
    matrix = build_matrix(tmp_path, tmp_path, trigger="per-commit")
    assert [(e["name"], e["runner"]) for e in matrix["include"]] == [
        ("a", "b300-4gpu"),
        ("a", "b200-4gpu"),
        ("b", "gb200-4gpu"),
    ]


def _checks_fixture():
    def mk(conc, la, lr, ta, tr, threshold=0.95):
        return {
            "conc": conc,
            "Latency (tps/user)": {
                "actual": la,
                "ref": lr,
                "floor": lr * threshold,
                "passed": la >= lr * threshold,
            },
            "Throughput (tps/gpu)": {
                "actual": ta,
                "ref": tr,
                "floor": tr * threshold,
                "passed": ta >= tr * threshold,
            },
        }

    return [
        mk(1, 446.43, 423.21, 10014.97, 9679.21),
        mk(2, 315.46, 312.51, 14877.08, 14635.51),
        mk(16, 76.63, 78.31, 29807.71, 30845.64),
    ]


def test_format_perf_reference_table_columns_and_pct():
    lines = format_perf_reference_table(_checks_fixture())
    header, rule, *body = lines
    assert "Conc" in header
    assert "Lat actual" in header
    assert "Lat ref" in header
    assert "Lat floor" in header
    # Header makes the comparison base explicit so readers do not have to
    # guess whether the percentage is against `ref` or the threshold floor.
    assert "Lat actual/ref" in header
    assert "Thru actual" in header
    assert "Thru ref" in header
    assert "Thru floor" in header
    assert "Thru actual/ref" in header
    assert set(rule) == {"-"}
    assert len(body) == 3
    assert "446.43" in body[0]  # actual
    assert "423.21" in body[0]  # ref
    assert "402.05" in body[0]  # floor = 423.21 * 0.95
    # 446.43 / 423.21 = 1.0549... -> 105.5%
    assert "105.5%" in body[0]
    # 76.63 / 78.31 = 0.9785... -> 97.9% (below 100%, sanity)
    assert "97.9%" in body[2]


def test_format_perf_reference_table_empty_when_no_checks():
    assert format_perf_reference_table([]) == []


def test_format_perf_reference_markdown_table_has_header_and_alignment():
    lines = format_perf_reference_markdown_table(_checks_fixture())
    assert lines[0].startswith("| Conc |")
    assert "Lat ref" in lines[0]
    assert "Lat floor" in lines[0]
    assert "Lat actual/ref" in lines[0]
    assert "Thru ref" in lines[0]
    assert "Thru floor" in lines[0]
    assert "Thru actual/ref" in lines[0]
    # Alignment row: all-right-aligned (`---:`)
    assert "---:" in lines[1]
    # Body rows
    assert lines[2].startswith("| 1 |")
    assert "446.43" in lines[2]  # actual
    assert "423.21" in lines[2]  # ref
    assert "402.05" in lines[2]  # floor
    assert "105.5%" in lines[2]
    assert "97.9%" in lines[-1]


def test_format_perf_reference_markdown_table_empty_when_no_checks():
    assert format_perf_reference_markdown_table([]) == []


def test_step_summary_embeds_perf_reference_table():
    rows = extract_perf_summary_rows(PERF_CSV_FIXTURE)
    task = {
        "perf_threshold": 0.9,
        "perf_reference": {16: [33.0, 26000.0]},
    }
    check = check_perf_reference(task, _command_results_with(rows), ["perf"])
    summary = "\n".join(
        build_step_summary_lines(_base_result(perf_reference_check=check))
    )
    # Comparison table interleaved so a passing run still shows actual,
    # raw ref (non-threshold), threshold-adjusted floor, and actual/ref %.
    assert "| Conc | Lat actual | Lat ref | Lat floor | Lat actual/ref" in summary
    assert "Thru floor" in summary
    assert "Thru actual/ref" in summary
    assert "| 16 |" in summary
    assert "%" in summary


def test_perf_reference_table_rendered_for_passing_check(capsys):
    rows = extract_perf_summary_rows(PERF_CSV_FIXTURE)
    task = {
        "perf_threshold": 0.9,
        "perf_reference": {16: [33.0, 26000.0]},
    }
    check_perf_reference(task, _command_results_with(rows), ["perf"])
    out = capsys.readouterr().out
    # Even when status=passed, the per-conc comparison table is now printed
    # to stdout (previously only failures were detailed).
    assert "[perf-ref] threshold=0.9, status=passed" in out
    assert "[perf-ref]   Conc" in out
    assert "[perf-ref]   ---" in out
    assert "%" in out


def test_slurm_server_command_inherits_readiness_timeout():
    assert configure_slurm_server_command("ts serve --model example", 7200) == (
        "ts serve --model example --engine-startup-timeout 7200"
    )
    explicit = "ts serve --model example --engine-startup-timeout 300"
    assert configure_slurm_server_command(explicit, 7200) == explicit
    assert configure_slurm_server_command("python serve.py", 7200) == "python serve.py"


def test_jit_caches_are_redirected_off_the_work_dir():
    env = {"RUNNER_NAME": "gb200-1gpu-0"}
    resolved = get_jit_cache_env(env)
    assert resolved == {
        "TRITON_CACHE_DIR": "/tmp/ci-jit-cache-gb200-1gpu-0/triton",
        "CUTE_DSL_CACHE_DIR": "/tmp/ci-jit-cache-gb200-1gpu-0/cute_dsl",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/ci-jit-cache-gb200-1gpu-0/torchinductor",
        "TORCH_EXTENSIONS_DIR": "/tmp/ci-jit-cache-gb200-1gpu-0/torch_extensions",
    }


def test_stale_torch_extension_build_is_removed(tmp_path):
    cache_root = tmp_path / "torch_extensions"
    locked_build = cache_root / "ext_a"
    complete_build = cache_root / "ext_b"
    locked_build.mkdir(parents=True)
    complete_build.mkdir()
    (locked_build / "lock").touch()
    (locked_build / "partial.so").touch()
    (complete_build / "complete.so").touch()

    pipeline.remove_stale_torch_extension_builds(
        {"TORCH_EXTENSIONS_DIR": str(cache_root)}, dry_run=False
    )

    assert not locked_build.exists()
    assert (complete_build / "complete.so").exists()


def test_stale_torch_extension_build_survives_dry_run(tmp_path, capsys):
    pipeline.remove_stale_torch_extension_builds({}, dry_run=False)
    pipeline.remove_stale_torch_extension_builds(
        {"TORCH_EXTENSIONS_DIR": str(tmp_path / "missing")}, dry_run=True
    )
    locked_build = tmp_path / "torch_extensions" / "ext_a"
    locked_build.mkdir(parents=True)
    (locked_build / "lock").touch()

    pipeline.remove_stale_torch_extension_builds(
        {"TORCH_EXTENSIONS_DIR": str(locked_build.parent)}, dry_run=True
    )

    assert locked_build.exists()
    assert "[dry-run] remove stale torch extension build" in capsys.readouterr().out


def test_stale_torch_extension_cleanup_fails_if_lock_survives(tmp_path, monkeypatch):
    locked_build = tmp_path / "torch_extensions" / "ext_a"
    locked_build.mkdir(parents=True)
    (locked_build / "lock").touch()
    monkeypatch.setattr(pipeline.shutil, "rmtree", lambda *_args, **_kwargs: None)

    with pytest.raises(RuntimeError, match="failed to remove stale"):
        pipeline.remove_stale_torch_extension_builds(
            {"TORCH_EXTENSIONS_DIR": str(locked_build.parent)}, dry_run=False
        )


def test_jit_cache_env_keeps_explicit_overrides():
    env = {"RUNNER_NAME": "gb200-1gpu-0", "TRITON_CACHE_DIR": "/mnt/triton"}
    assert "TRITON_CACHE_DIR" not in get_jit_cache_env(env)


def test_npu_model_task_can_plan_eval(capsys):
    repo_root = Path(__file__).resolve().parents[2]
    result = pipeline.execute_task(
        config="test/ci/eval/qwen3-0.6b-evalscope-gsm8k-npu.yaml",
        runner="tokenspeed-npu-arm64-1npu",
        work_dir=str(repo_root),
        dry_run=True,
        print_plan=True,
        result_json=None,
    )
    assert result == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["stages"] == ["install", "server", "eval"]


FAKE_SERVER = textwrap.dedent("""
    import http.server
    import json
    import sys
    from pathlib import Path

    port, phase, fail = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "fail"
    role_log = (
        sys.argv[4] if len(sys.argv) > 4 and not sys.argv[4].startswith("-") else None
    )
    record = {"phase": phase, "pid": 7, "rank": 0, "role": None, "span_id": 0,
              "parent_id": None, "event": "end", "wall_time_ns": 0,
              "duration_s": 2.5, "status": "ok", "error_type": None,
              "jit_compiles": 3, "jit_compile_s": 1.25}
    line = "[RANK 0] INFO startup_timing " + json.dumps(record)
    if role_log:
        path = Path(role_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(line + "\\n")
        print(f"[epd] starting prefill log={role_log}", flush=True)
    else:
        print(line, flush=True)
    if fail:
        sys.exit(1)

    class Ready(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

    http.server.HTTPServer(("127.0.0.1", port), Ready).serve_forever()
    """)


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _run_timed_eval_task(
    monkeypatch,
    tmp_path,
    *,
    server_mode,
    retries=0,
    install=(),
    eval_command=None,
    external_server=False,
    role_log=None,
    task_fields=None,
):
    """Run an eval task through a real server process and a real command."""
    (tmp_path / "fake_server.py").write_text(FAKE_SERVER)
    port = _free_port()
    server_command = f"python3 fake_server.py {port} graph.capture {server_mode}"
    if role_log is not None:
        server_command += f" {role_log}"
    external_process = None
    if external_server:
        # Stand in for the multi-node server step, whose output the Slurm
        # script tees into the shared artifacts directory.
        server_log = tmp_path / ".ci-artifacts" / "server.log"
        server_log.parent.mkdir(parents=True)
        external_process = subprocess.Popen(
            shlex.split(server_command),
            cwd=tmp_path,
            stdout=server_log.open("w"),
            stderr=subprocess.STDOUT,
        )
    test_command = eval_command or (
        "python3 -c \"print('INFO startup_timing "
        '{\\"phase\\":\\"weights.target\\",\\"event\\":\\"end\\",'
        '\\"duration_s\\":4.0,\\"status\\":\\"ok\\"}'
        "')\""
    )
    task = {
        "name": "timed-eval",
        "type": "eval",
        "runner": {"labels": ["gb200-1gpu"]},
        "retries": retries,
        "install": list(install),
        "server": {
            # The pipeline appends Slurm-only flags; the fake ignores them.
            "command": server_command,
            "ready": {"url": f"http://127.0.0.1:{port}/readiness", "interval": 1},
        },
        "eval": {"command": test_command},
        **(task_fields or {}),
    }
    captured_env = {}

    def setup_without_manager(runner, env, cwd, dry_run, reuse_state, setup_mode):
        captured_env.update(env)
        return env, None

    monkeypatch.setattr(pipeline, "normalize_task", lambda path, root: task)
    monkeypatch.setattr(pipeline, "summarize_task_targets", lambda *_: {})
    monkeypatch.setattr(pipeline, "get_jit_cache_env", lambda *_: {})
    monkeypatch.setattr(pipeline, "setup_runner", setup_without_manager)
    result_json = tmp_path / "result.json"
    try:
        return_code = pipeline.execute_task(
            config="task.yaml",
            runner="gb200-1gpu",
            work_dir=str(tmp_path),
            dry_run=False,
            print_plan=False,
            result_json=str(result_json),
            setup_mode="slurm",
            external_server=external_server,
        )
    finally:
        if external_process is not None:
            external_process.kill()
            external_process.wait()
    return return_code, json.loads(result_json.read_text()), captured_env


def test_result_records_serving_startup_and_command_time(monkeypatch, tmp_path):
    return_code, result, env = _run_timed_eval_task(
        monkeypatch, tmp_path, server_mode="serve"
    )

    assert return_code == 0
    assert env["TOKENSPEED_STARTUP_TIMING"] == "1"
    startup = result["serving_startup"]
    assert result["duration_s"] >= startup["waits"][0]["duration_s"]
    assert [(w["attempt"], w["ready"]) for w in startup["waits"]] == [(1, True)]
    (eval_command,) = result["command_results"]
    assert eval_command["duration_s"] >= 0
    assert eval_command["started_at"] >= result["started_at"]
    # One span from the managed server's log, one from a server the test
    # command started itself.
    assert [(s["phase"], s["source"]) for s in startup["spans"]] == [
        ("graph.capture", "server.log"),
        ("weights.target", "command_results[0]"),
    ]
    assert startup["phases"]["graph.capture"]["max_duration_s"] == 2.5
    assert startup["phases"]["graph.capture"]["jit_compiles"] == 3
    assert startup["phases"]["weights.target"]["max_duration_s"] == 4.0


def test_serving_startup_keeps_failed_waits_of_every_attempt(monkeypatch, tmp_path):
    return_code, result, _ = _run_timed_eval_task(
        monkeypatch, tmp_path, server_mode="fail", retries=1
    )

    assert return_code == 1
    assert "server exited before readiness" in result["error"]
    startup = result["serving_startup"]
    assert [(w["attempt"], w["ready"]) for w in startup["waits"]] == [
        (1, False),
        (2, False),
    ]
    # The failed server still logged the phases it finished.
    assert list(startup["phases"]) == ["graph.capture"]


def test_external_server_reads_startup_spans_from_shared_server_log(
    monkeypatch, tmp_path
):
    return_code, result, _ = _run_timed_eval_task(
        monkeypatch, tmp_path, server_mode="serve", external_server=True
    )

    assert return_code == 0
    assert result["server_mode"] == "external"
    startup = result["serving_startup"]
    assert [(w["attempt"], w["ready"]) for w in startup["waits"]] == [(1, True)]
    assert [(s["phase"], s["source"]) for s in startup["spans"]] == [
        ("graph.capture", "server.log"),
        ("weights.target", "command_results[0]"),
    ]


def test_attempt_failing_before_server_reports_no_earlier_server_spans(
    monkeypatch, tmp_path
):
    # Install passes once, then fails; eval always fails. Attempt 1 starts
    # the server and logs its spans; attempt 2 stops at install.
    install = (
        'python3 -c "import os, sys; '
        "sys.exit(1) if os.path.exists('installed') else open('installed', 'w')\""
    )
    return_code, result, _ = _run_timed_eval_task(
        monkeypatch,
        tmp_path,
        server_mode="serve",
        retries=1,
        install=[install],
        eval_command="python3 -c 'import sys; sys.exit(1)'",
    )

    assert return_code == 1
    assert result["executed_stages"] == ["install"]
    startup = result["serving_startup"]
    assert [(w["attempt"], w["ready"]) for w in startup["waits"]] == [(1, True)]
    assert startup["spans"] == []
    assert startup["phases"] == {}


def test_eval_accept_rate_reads_server_log_cut_inside_a_character(tmp_path):
    # An external server's log can be read while another node appends to it,
    # ending inside a multibyte character.
    server_log = tmp_path / "server.log"
    server_log.write_bytes(b"INFO accept_rate: 0.75\n" + "INFO caf\u00e9".encode()[:-1])

    summary = pipeline.summarize_eval_accept_rate(
        {"type": "eval"}, [], ["server", "eval"], server_log, tmp_path
    )

    assert summary == {"accept_rate": 0.75, "samples": 1}


def test_eval_accept_rate_reads_announced_worker_logs_once(tmp_path):
    artifacts = tmp_path / ".ci-artifacts"
    (artifacts / "pd").mkdir(parents=True)
    (artifacts / "pd" / "decode.log").write_text("INFO accept_rate: 0.75\n")
    server_log = artifacts / "server.log"
    server_log.write_text("[pd] decode log=.ci-artifacts/pd/decode.log\n" * 2)

    summary = pipeline.summarize_eval_accept_rate(
        {"type": "eval"}, [], ["server", "eval"], server_log, artifacts
    )

    assert summary == {"accept_rate": 0.75, "samples": 1}


@pytest.mark.parametrize(
    ("log_line", "error"),
    [
        ("accept_rate: 0.70", None),
        ("accept_rate: 0.23 accept_rate: 0.57", None),
        ("accept_rate: 0.02", "accept rate 0.02 is below threshold 0.4"),
        ("no speculation", "no accept rate was found"),
    ],
)
def test_eval_fails_when_the_accept_rate_is_too_low(
    monkeypatch, tmp_path, log_line, error
):
    return_code, result, _ = _run_timed_eval_task(
        monkeypatch,
        tmp_path,
        server_mode="serve",
        eval_command=f"echo '{log_line}'",
        task_fields={"accept_rate_threshold": 0.4},
    )

    assert return_code == (0 if error is None else 1)
    assert result["ok"] is (error is None)
    if error is not None:
        assert error in result["error"]


def _eval_task_with_accept_rate_threshold(threshold):
    import yaml as _yaml

    task = _yaml.safe_load(_default_body("eval-a", ["slurm-gb200-4gpu"]))
    task["type"] = "eval"
    task["workflow_stage"] = "model-test"
    task["accept_rate_threshold"] = threshold
    return task


@pytest.mark.parametrize("threshold", ["0.4", True, 0, 1.5])
def test_accept_rate_threshold_must_be_a_rate(threshold):
    task = _eval_task_with_accept_rate_threshold(threshold)

    with pytest.raises(ValueError, match=r"must be a number in \(0, 1\]"):
        pipeline.validate_task(task, Path("eval-a.yaml"))


@pytest.mark.parametrize("threshold", [0.4, 1])
def test_accept_rate_threshold_accepts_a_rate(threshold):
    task = _eval_task_with_accept_rate_threshold(threshold)

    pipeline.validate_task(task, Path("eval-a.yaml"))


def test_disaggregated_server_reads_announced_role_logs(monkeypatch, tmp_path):
    return_code, result, _ = _run_timed_eval_task(
        monkeypatch,
        tmp_path,
        server_mode="serve",
        role_log=".ci-artifacts/epd-test/prefill.log",
    )

    assert return_code == 0
    startup = result["serving_startup"]
    assert [(s["phase"], s["source"]) for s in startup["spans"]] == [
        ("graph.capture", "epd-test/prefill.log"),
        ("weights.target", "command_results[0]"),
    ]
    assert startup["phases"]["graph.capture"]["max_duration_s"] == 2.5
