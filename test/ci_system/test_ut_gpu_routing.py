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
import tarfile
from pathlib import Path

import pytest
import yaml
from slurm_submit import (
    PackedTask,
    Submission,
    Task,
    load_task_pack,
    render_pack_script,
    render_script,
    write_report,
)
from ut_gpu_routing import route_pack_dispatchers, route_unit_tests


def test_only_spare_dispatcher_candidates_visit_gb300():
    packs = [{"name": f"pack-{i}"} for i in range(8)]
    routed = route_pack_dispatchers(packs, 0, 1, False)
    assert [p["name"] for p in routed if p["try_gb300"]] == ["pack-0"]
    assert not any(p["try_gb200"] for p in routed)
    # Idle dispatchers may probe independently; Slurm admission enforces the
    # global two-node limit instead of excluding later packs up front.
    routed = route_pack_dispatchers(packs, 18, 9, False)
    assert all(p["try_gb300"] for p in routed)
    assert all(p["try_gb200"] for p in routed)
    assert not any(p["try_gb300"] for p in route_pack_dispatchers(packs, 18, 0, False))


def test_b200_fallback_keeps_every_task_eligible_without_slurm_dispatchers():
    packs = [{"name": f"pack-{i}"} for i in range(10)]
    routed = route_pack_dispatchers(packs, 0, 0, True)
    assert [p["name"] for p in routed if p["try_b200"]] == [p["name"] for p in packs]
    assert not any(p["try_gb200"] or p["try_gb300"] for p in routed)
    assert not any(p["try_b200"] for p in route_pack_dispatchers(packs, 0, 9, False))
    small = route_pack_dispatchers(packs[:3], 18, 9, True)
    assert all(p["try_gb200"] and p["try_gb300"] and p["try_b200"] for p in small)


def test_switch_preserves_selection_and_packs_four_with_remainder():
    entries = [
        dict(
            name=f"ut-{index}",
            config=f"ut-{index}.yaml",
            type="ut",
            workflow_stage="unit-test",
            runner="b200v2-1gpu",
            optional=False,
            changed_paths="test/runtime/test_example.py",
        )
        for index in range(5)
    ]
    other = [
        {**entries[0], "runner": "b200v2-2gpu"},
        {**entries[0], "type": "eval", "workflow_stage": "model-test"},
        {**entries[0], "runner": "amd-mi355-1gpu"},
    ]
    original = {"include": entries + other}
    local, packs = route_unit_tests(original, "b200", "b200", "b200v2")
    assert local == original
    assert packs == {"include": []}

    local, packs = route_unit_tests(original, "gb200", "b200", "b200v2")
    assert local["include"] == other
    assert [len(group["tasks"]) for group in packs["include"]] == [4, 1]
    assert [task for group in packs["include"] for task in group["tasks"]] == [
        {**entry, "runner": "b200-1gpu"} for entry in entries
    ]
    assert [t for p in packs["include"] for t in p["b200_matrix"]["include"]] == entries
    assert all(
        sum(int(t["runner"].split("-")[-1][0]) for t in p["b200_matrix"]["include"])
        <= 4
        for p in packs["include"]
    )
    assert original["include"] == entries + other
    with pytest.raises(ValueError, match="backend"):
        route_unit_tests(original, "gb200-typo", "b200", "b200v2")


def test_two_gpu_switch_is_independent_and_packs_pairs_with_remainder():
    entries = [
        dict(
            name=f"ut-{index}",
            type="ut",
            workflow_stage="unit-test",
            runner="b200v2-2gpu",
        )
        for index in range(3)
    ]
    single = {**entries[0], "name": "single", "runner": "b200v2-1gpu"}
    other = [
        {**entries[0], "runner": "b200v2-4gpu"},
        {**entries[0], "type": "eval", "workflow_stage": "model-test"},
    ]
    original = {"include": [single, *entries, *other]}
    local, packs = route_unit_tests(original, "b200", "gb200", "b200v2")
    assert local["include"] == [single, *other]
    assert [group["name"] for group in packs["include"]] == [
        "ut-2gpu-pack-1",
        "ut-2gpu-pack-2",
    ]
    assert [len(group["tasks"]) for group in packs["include"]] == [2, 1]
    assert [task for group in packs["include"] for task in group["tasks"]] == [
        {**entry, "runner": "b200-2gpu"} for entry in entries
    ]
    assert [t for p in packs["include"] for t in p["b200_matrix"]["include"]] == entries
    assert all(
        sum(int(t["runner"].split("-")[-1][0]) for t in p["b200_matrix"]["include"])
        <= 4
        for p in packs["include"]
    )
    local, both = route_unit_tests(original, "gb200", "gb200", "b200v2")
    assert local["include"] == other
    assert both["include"][0] == {
        "name": "ut-1gpu-pack-1",
        "tasks": [{**single, "runner": "b200-1gpu"}],
        "b200_matrix": {"include": [single]},
    }
    assert both["include"][1:] == packs["include"]
    with pytest.raises(ValueError, match="2-GPU UT backend"):
        route_unit_tests(original, "b200", "typo", "b200v2")


def test_two_gpu_pack_respects_node_capacity(tmp_path):
    entries = []
    for index in range(3):
        config = f"ut-{index}.yaml"
        (tmp_path / config).write_text(
            yaml.safe_dump(
                {
                    "api_version": "ci.tokenspeed.io/v1",
                    "name": f"ut-{index}",
                    "type": "ut",
                    "workflow_stage": "unit-test",
                    "triggers": ["manual"],
                    "runner": {"labels": ["b200-2gpu"]},
                    "ut": {"command": "true"},
                }
            )
        )
        entries.append({"config": config, "runner": "b200-2gpu"})
    manifest = tmp_path / "pack.json"
    manifest.write_text(json.dumps(entries[:2]))
    assert [item.task.gpus for item in load_task_pack(tmp_path, manifest)] == [2, 2]
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="four GPUs"):
        load_task_pack(tmp_path, manifest)


def test_finish_requires_the_selected_unit_branch(tmp_path):
    workflow = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2]
            / ".github/workflows/nvidia-b200-tests.yml"
        ).read_text()
    )
    script = workflow["jobs"]["finish"]["steps"][0]["run"]
    env = {
        **os.environ,
        "SCAN_RESULT": "success",
        "UNIT_HAS_TASKS": "false",
        "UNIT_TEST_RESULT": "skipped",
        "GB200_UNIT_HAS_TASKS": "true",
        "GB200_UNIT_TEST_RESULT": "success",
        "MODEL_HAS_TASKS": "false",
        "MODEL_TEST_RESULT": "skipped",
    }
    assert (
        subprocess.run(["bash", "-c", script], env=env, capture_output=True).returncode
        == 0
    )
    env["GB200_UNIT_TEST_RESULT"] = "skipped"
    assert (
        subprocess.run(["bash", "-c", script], env=env, capture_output=True).returncode
        == 1
    )
    env["GB200_UNIT_HAS_TASKS"] = "false"
    assert (
        subprocess.run(["bash", "-c", script], env=env, capture_output=True).returncode
        == 0
    )
    env["SCAN_RESULT"] = "failure"
    assert (
        subprocess.run(["bash", "-c", script], env=env, capture_output=True).returncode
        == 1
    )


@pytest.mark.parametrize("effective_runner", ["b200-1gpu", "gb300-1gpu"])
def test_slurm_executes_declared_runner_with_inherited_arc_alias(
    tmp_path, effective_runner
):
    """Exercise pipeline validation through the generated Slurm shell."""
    commands = tmp_path / "bin"
    commands.mkdir()
    srun = commands / "srun"
    # Replace the unavailable Slurm/container boundary, but execute the real CLI.
    srun.write_text("""#!/usr/bin/env python3
import os,sys
args = sys.argv[sys.argv.index("test/ci_system/pipeline.py"):]
args = [f"--work-dir={os.getcwd()}" if a.startswith("--work-dir=") else a for a in args]
os.execv(sys.executable, [sys.executable, *args, "--dry-run"])
""")
    srun.chmod(0o755)
    source = tmp_path / "source.tar"
    with tarfile.open(source, "w"):
        pass
    task = Task(
        "test/ci/ut/ut-tokenspeed-kernel-part-ii.yaml",
        "ut-tokenspeed-kernel-part-ii",
        "ut",
        effective_runner,
        1,
        declared_runner="b200-1gpu" if effective_runner == "gb300-1gpu" else None,
    )
    script = render_script(task, source, tmp_path / "runs", tmp_path / "cache", "image")
    # Replace GPU device nodes at the same boundary as the fake srun above.
    devices = tmp_path / "devices"
    devices.mkdir()
    (devices / "nvidia0").touch()
    script = script.replace("/dev/nvidia", str(devices / "nvidia"))
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{commands}:{os.environ['PATH']}",
            "TOKENSPEED_B200_RUNNER_LABEL": "b200v2",
            "SLURM_JOB_ID": "123",
            "SLURM_JOB_GPUS": "0",
            "SLURM_TMPDIR": str(tmp_path),
        },
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["runner"] == effective_runner


@pytest.mark.parametrize("failure", ["exit", "missing", "optional"])
def test_pack_keeps_sibling_results_and_reports_failure(tmp_path, failure):
    """Run the generated shell, replacing only the unavailable Slurm boundary."""
    commands = tmp_path / "bin"
    commands.mkdir()
    (commands / "scontrol").write_text("#!/bin/sh\necho RealMemory=1024\n")
    (commands / "srun").write_text("""#!/usr/bin/env python3
import json,os,sys,time
from pathlib import Path
mounts = next(a.split("=",1)[1] for a in sys.argv if a.startswith("--container-mounts="))
directory = Path(next(m.rsplit(":",1)[0] for m in mounts.split(",") if m.endswith(":/workspace/.ci-artifacts")))
slot = int(directory.name)
print(f"task {slot}", flush=True)
assert os.environ["RUNNER_NAME"].endswith(f"-{slot}")
assert os.environ["TOKENSPEED_CI_CHANGED_PATHS"] == f"test-{slot}.py"
container_env = next(a.split("=",1)[1] for a in sys.argv if a.startswith("--container-env="))
assert "FLASHINFER_WORKSPACE_BASE" in container_env.split(",")
assert os.environ["FLASHINFER_WORKSPACE_BASE"] == "/home/runner"
assert "TRITON_CACHE_DIR" in container_env.split(",")
assert os.environ["TRITON_CACHE_DIR"] == "/home/runner/.cache/triton"
gpus = int(os.environ["PACK_GPU_COUNT"])
assert f"--gres=gpu:{gpus}" in sys.argv
assert f"--cpus-per-task={2 * gpus}" in sys.argv
assert f"--mem={256 * gpus}" in sys.argv
assert os.environ["MAX_JOBS"] == str(2 * gpus)
if slot == 1:
    time.sleep(0.1)
if slot == 0 and os.environ["FAILURE"] == "missing":
    sys.exit(0)
(directory / "result.json").write_text(json.dumps({"ok": slot == 1}))
sys.exit(1 if slot == 0 else 0)
""")
    for executable in commands.iterdir():
        executable.chmod(0o755)
    source = tmp_path / "source.tar"
    with tarfile.open(source, "w"):
        pass
    gpus = 2 if failure == "exit" else 1
    packed = [
        PackedTask(
            Task(f"ut-{slot}.yaml", f"ut-{slot}", "ut", f"b200-{gpus}gpu", gpus),
            failure == "optional" and slot == 0,
            f"test-{slot}.py",
        )
        for slot in range(2)
    ]
    runs = tmp_path / "runs"
    script = render_pack_script(packed, source, runs, tmp_path / "cache", "image")
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{commands}:{os.environ['PATH']}",
            "FAILURE": failure,
            "PACK_GPU_COUNT": str(gpus),
            "SLURM_JOB_ID": "123",
            "SLURM_CPUS_ON_NODE": "8",
            "SLURMD_NODENAME": "node",
            "SLURM_TMPDIR": str(tmp_path),
        },
    )
    assert result.returncode == (0 if failure == "optional" else 1), result.stderr
    assert (runs / "123/1/exit-code").read_text().strip() == "0"
    assert (runs / "123/0/exit-code").read_text().strip() != "0"
    assert not list(tmp_path.glob("tokenspeed-*"))
    submissions = [
        Submission(item.task, "123", runs / "123" / str(slot) / "task.log", slot)
        for slot, item in enumerate(packed)
    ]
    report = tmp_path / "report"
    write_report(
        submissions,
        {"123": {"state": "FAILED", "elapsed": "1s", "exit_code": "1:0"}},
        runs,
        report,
    )
    rows = json.loads((report / "manifest.json").read_text())
    assert [row["state"] for row in rows] == ["FAILED", "COMPLETED"]
    assert rows[1]["exit_code"] == "0:0"
    assert (report / "123-0.log").read_text().strip() == "task 0"
    assert (report / "123-1.log").read_text().strip() == "task 1"
    assert json.loads((report / "123-1-result.json").read_text())["ok"] is True


@pytest.mark.skipif(sys.platform != "linux", reason="Slurm job scripts target Linux.")
@pytest.mark.parametrize("partition", ["i", "ii"])
def test_packed_runtime_partition_can_finish_after_one_hour(tmp_path, partition):
    """Execute the packed script with a Slurm step requiring 70 minutes."""
    commands = tmp_path / "bin"
    commands.mkdir()
    (commands / "scontrol").write_text("#!/bin/sh\necho RealMemory=1024\n")
    (commands / "ldconfig").write_text("#!/bin/sh\nexit 0\n")
    # Slurm and the container are unavailable in this test environment.
    (commands / "srun").write_text("""#!/usr/bin/env python3
import json,sys
from pathlib import Path
minutes = int(next(a.split("=",1)[1] for a in sys.argv if a.startswith("--time=")))
if minutes < 70:
    sys.exit(124)
mounts = next(a.split("=",1)[1] for a in sys.argv if a.startswith("--container-mounts="))
directory = Path(next(m.rsplit(":",1)[0] for m in mounts.split(",") if m.endswith(":/workspace/.ci-artifacts")))
(directory / "result.json").write_text(json.dumps({"ok": True}))
""")
    for executable in commands.iterdir():
        executable.chmod(0o755)
    source = tmp_path / "source.tar"
    with tarfile.open(source, "w"):
        pass
    task = Task(
        f"test/ci/ut/ut-runtime-1gpu-part-{partition}.yaml",
        f"ut-runtime-1gpu-part-{partition}",
        "ut",
        "b200-1gpu",
        1,
    )
    runs = tmp_path / "runs"
    script = render_pack_script(
        [PackedTask(task, False, None)], source, runs, tmp_path / "cache", "image"
    )
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{commands}:{os.environ['PATH']}",
            "SLURM_JOB_ID": "123",
            "SLURM_CPUS_ON_NODE": "8",
            "SLURMD_NODENAME": "node",
            "SLURM_TMPDIR": str(tmp_path),
        },
    )
    assert result.returncode == 0, result.stderr
    assert (runs / "123/0/exit-code").read_text().strip() == "0"
    assert json.loads((runs / "123/0/result.json").read_text())["ok"] is True
