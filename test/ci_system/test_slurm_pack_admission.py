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
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from slurm_pack_admission import pack_started
from slurm_submit import Task, capacity_available, main, parse_args
from test_slurm_submit import write_task


def command(path, name, body):
    target = path / name
    target.write_text(f"#!{sys.executable}\n{body}")
    target.chmod(0o755)


def test_borrow_uses_idle_nodes_despite_pessimistic_start_estimate(
    tmp_path, monkeypatch
):
    command(tmp_path, "sinfo", "print('node-a|idle|gpu:4')\n")
    command(
        tmp_path,
        "sbatch",
        "import sys\nprint('Job 123 to start at 2999-01-01T00:00:00', file=sys.stderr)\n",
    )
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    args = parse_args(
        [
            "--config",
            "unused.yaml",
            "--artifact-root",
            str(tmp_path),
            "--cache-dir",
            str(tmp_path),
            "--container-image",
            "image",
        ]
    )
    tasks = [Task("task-pack", "pack", "ut", "gb300-4gpu", 4)]
    assert not capacity_available(tasks, args)
    assert capacity_available(tasks, args, estimate_start=False)
    command(tmp_path, "sinfo", "print('node-a|alloc|gpu:4')\n")
    assert not capacity_available(tasks, args, estimate_start=False)


@pytest.fixture
def pack(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    config = write_task(repo, runner="b200-1gpu", task_type="ut")
    subprocess.run(["git", "init", "-q", repo], check=True)
    subprocess.run(["git", "-C", repo, "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            repo,
            "-c",
            "user.name=lightseek-bot",
            "-c",
            "user.email=243258330+lightseek-bot@users.noreply.github.com",
            "commit",
            "-qsm",
            "Add test task",
        ],
        check=True,
    )
    manifest = tmp_path / "pack.json"
    manifest.write_text(json.dumps([{"config": config, "runner": "b200-1gpu"}]))
    commands = tmp_path / "bin"
    commands.mkdir()
    monkeypatch.setenv("PATH", f"{commands}:{os.environ['PATH']}")
    return repo, manifest, commands


def test_gb200_idle_pack_uses_actual_admission(pack, tmp_path):
    repo, manifest, commands = pack
    submitted = tmp_path / "submitted"
    admitted = tmp_path / "admitted"
    command(commands, "sinfo", "print('node-a|idle|gpu:4')\n")
    command(
        commands,
        "sbatch",
        f"""import sys
from pathlib import Path
if '--test-only' in sys.argv:
    print('Job 123 to start at 2999-01-01T00:00:00', file=sys.stderr)
else:
    Path({str(submitted)!r}).touch()
    print('123')
""",
    )
    command(
        commands,
        "scontrol",
        f"""from pathlib import Path
Path({str(admitted)!r}).touch()
print('JobId=123 JobState=RUNNING')
""",
    )
    report = tmp_path / "report"
    args = [
        f"--repo-root={repo}",
        f"--task-pack={manifest}",
        f"--artifact-root={tmp_path / 'artifacts'}",
        f"--cache-dir={tmp_path / 'cache'}",
        f"--report-dir={report}",
        "--container-image=image",
        "--require-idle",
    ]
    assert main(args) == 0
    assert submitted.exists(), "idle capacity should be tried despite the forecast"
    assert admitted.exists(), "fallback must wait for actual admission"
    assert not (report / "availability.json").exists()
    submitted.unlink()
    admitted.unlink()
    assert main([*args, "--render"]) == 0
    assert not submitted.exists()
    assert not admitted.exists()


def test_concurrent_packs_share_two_node_budget(tmp_path, monkeypatch):
    """Real processes/locks; only the unavailable Slurm service is replaced."""
    commands = tmp_path / "bin"
    commands.mkdir()
    ledger = tmp_path / "jobs"
    ledger.write_text("")
    command(commands, "squeue", f"print(open({str(ledger)!r}).read(), end='')\n")
    monkeypatch.setenv("PATH", f"{commands}:{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
    script = f"""
import time
from pathlib import Path
from slurm_pack_admission import BORROW_COMMENT, gb300_pack_slot
with gb300_pack_slot(Path({str(tmp_path)!r})) as available:
    if available:
        time.sleep(0.1)
        with open({str(ledger)!r}, 'a') as f:
            f.write(BORROW_COMMENT + '|1|PENDING\\n')
    print(available)
"""
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(3)
    ]
    results = [worker.communicate(timeout=10) for worker in workers]
    assert [worker.returncode for worker in workers] == [0, 0, 0], results
    assert sorted(stdout.strip() for stdout, _ in results) == ["False", "True", "True"]
    # The submitting processes have exited: their still-pending jobs continue
    # to consume both slots. A completed job frees exactly one slot.
    ledger.write_text(
        "tokenspeed-ut-pack-gb300|1|COMPLETING\ntokenspeed-ut-pack-gb300|1|COMPLETED\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "True"


def fake_pending_job(tmp_path, monkeypatch, next_state):
    commands = tmp_path / "bin"
    commands.mkdir()
    state = tmp_path / "state"
    state.write_text("PENDING")
    command(
        commands,
        "scontrol",
        f"print('JobId=123 JobState=' + open({str(state)!r}).read())\n",
    )
    command(
        commands,
        "scancel",
        f"import sys\nassert sys.argv[1:] == ['--state=PENDING', '123']\nopen({str(state)!r}, 'w').write({next_state!r})\n",
    )
    monkeypatch.setenv("PATH", f"{commands}:{os.environ['PATH']}")


def test_pending_borrow_can_return_to_gb200(tmp_path, monkeypatch):
    fake_pending_job(tmp_path, monkeypatch, "CANCELLED")
    assert not pack_started("123", tmp_path, timeout=0)


def test_scheduler_query_failure_cancels_borrow(tmp_path, monkeypatch):
    commands = tmp_path / "bin"
    commands.mkdir()
    cancelled = tmp_path / "cancelled"
    command(commands, "scontrol", "raise SystemExit(1)\n")
    command(
        commands,
        "scancel",
        f"import sys\nopen({str(cancelled)!r}, 'w').write(sys.argv[1])\n",
    )
    monkeypatch.setenv("PATH", f"{commands}:{os.environ['PATH']}")
    with pytest.raises(subprocess.CalledProcessError):
        pack_started("123", tmp_path, timeout=0)
    assert cancelled.read_text() == "123"


def test_started_borrow_never_runs_again_on_gb200(tmp_path, monkeypatch):
    fake_pending_job(tmp_path, monkeypatch, "RUNNING")
    assert pack_started("123", tmp_path, timeout=0)
    # Even a terminal cancellation cannot erase the batch's execution marker.
    (tmp_path / "state").write_text("PENDING")
    command(
        tmp_path / "bin",
        "scancel",
        f"open({str(tmp_path / 'state')!r}, 'w').write('CANCELLED')\n",
    )
    (tmp_path / "123").mkdir()
    (tmp_path / "123" / "started").touch()
    assert pack_started("123", tmp_path, timeout=0)


def run_pack_action(tmp_path, repo, manifest, mode):
    """Run each action shell with its own step PID and output file."""
    project = Path(__file__).resolve().parents[2]
    (repo / "test/ci/run_slurm.sh").symlink_to(project / "test/ci/run_slurm.sh")
    (repo / "test/ci_system").symlink_to(project / "test/ci_system")
    action = yaml.safe_load(
        (project / ".github/actions/run-slurm-pack/action.yml").read_text()
    )
    env = dict(
        os.environ,
        TASKS=manifest.read_text(),
        MODE=mode,
        PR_NUMBER="",
        RUNNER_TEMP=str(tmp_path),
        TS_CI_ARTIFACT_ROOT=str(tmp_path / "artifacts"),
        TS_CI_CACHE_DIR=str(tmp_path / "cache"),
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
        ARTIFACT_URL="",
    )
    outputs = {}
    for index, step in enumerate(action["runs"]["steps"]):
        if "run" not in step:
            continue
        output = tmp_path / f"output-{index}"
        result = subprocess.run(
            ["bash", "-eo", "pipefail", "-c", "export STEP_PID=$$\n" + step["run"]],
            cwd=repo,
            env=dict(env, GITHUB_OUTPUT=str(output)),
            text=True,
            capture_output=True,
            timeout=15,
        )
        if output.exists():
            for line in output.read_text().splitlines():
                key, value = line.split("=", 1)
                outputs[f"steps.{step['id']}.outputs.{key}"] = value
        if result.returncode:
            break
    reference = action["outputs"]["availability"]["value"]
    return result, outputs.get(reference.removeprefix("${{").removesuffix("}}").strip())


@pytest.mark.parametrize(
    "mode,outcome,exit_code,availability",
    [
        ("gb200-queue", "INT", 130, None),
        ("gb200-queue", "TERM", 143, None),
        ("gb300-spare", "INT", 130, None),
        ("gb300-spare", "TERM", 143, None),
        ("gb200-queue", "COMPLETED", 0, "executed"),
        ("gb300-spare", "COMPLETED", 0, "executed"),
        ("gb200-idle", "BUSY", 0, "unavailable"),
        ("gb200-queue", "FAILED", 1, None),
    ],
)
def test_pack_action_cancellation_and_availability(
    pack, tmp_path, mode, outcome, exit_code, availability
):
    """Run the real action shells and dispatcher against local Slurm commands."""
    repo, manifest, commands = pack
    command(commands, "sinfo", "print('node|idle|gpu:4')" if outcome != "BUSY" else "")
    command(
        commands,
        "sbatch",
        """import os
from pathlib import Path
slot = Path(os.environ["TS_CI_ARTIFACT_ROOT"]) / "runs/123/0"
slot.mkdir(parents=True)
slot.joinpath("result.json").write_text('{"ok": true}')
slot.joinpath("exit-code").write_text("0")
print("123")
""",
    )
    cancelled = tmp_path / "cancelled"
    command(
        commands,
        "scancel",
        f"import sys\nwith open({str(cancelled)!r}, 'a') as log: print(*sys.argv[1:], file=log)",
    )
    # Signal only the step PID once the dispatcher is in admission or polling.
    interrupt = ""
    if outcome in {"INT", "TERM"}:
        interrupt = f'import os, signal\nos.kill(int(os.environ["STEP_PID"]), signal.SIG{outcome})\n'
    borrow = mode == "gb300-spare"
    command(commands, "squeue", "" if borrow else interrupt)
    command(
        commands,
        "scontrol",
        (interrupt if borrow else "") + "print('JobId=123 JobState=RUNNING')",
    )
    status = "FAILED|00:00:01|1:0" if outcome == "FAILED" else "COMPLETED|00:00:01|0:0"
    command(commands, "sacct", f"print('123|{status}')")

    result, reported = run_pack_action(tmp_path, repo, manifest, mode)
    jobs = cancelled.read_text().splitlines() if cancelled.exists() else []
    assert jobs == (["123"] if outcome in {"INT", "TERM"} else [])
    assert result.returncode == exit_code, result
    assert reported == availability
