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
import tarfile
from pathlib import Path

import pytest
import yaml
from slurm_submit import (
    PackedTask,
    Submission,
    Task,
    render_pack_script,
    render_script,
    write_report,
)
from ut_gpu_routing import route_unit_tests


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
    local, packs = route_unit_tests(original, "b200", "b200v2-1gpu")
    assert local == original
    assert packs == {"include": []}

    local, packs = route_unit_tests(original, "gb200", "b200v2-1gpu")
    assert local["include"] == other
    assert [len(group["tasks"]) for group in packs["include"]] == [4, 1]
    assert [task for group in packs["include"] for task in group["tasks"]] == [
        {**entry, "runner": "b200-1gpu"} for entry in entries
    ]
    assert original["include"] == entries + other
    with pytest.raises(ValueError, match="backend"):
        route_unit_tests(original, "gb200-typo", "b200v2-1gpu")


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


def test_slurm_executes_declared_runner_with_inherited_arc_alias(tmp_path):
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
        "b200-1gpu",
        1,
    )
    script = render_script(task, source, tmp_path / "runs", tmp_path / "cache", "image")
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
            "SLURM_TMPDIR": str(tmp_path),
        },
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["runner"] == "b200-1gpu"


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
    packed = [
        PackedTask(
            Task(f"ut-{slot}.yaml", f"ut-{slot}", "ut", "b200-1gpu", 1),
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
