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
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("install_cuda_deps.sh")


def run_helper(command: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-ec", f'source "$0"\n{command}', f"./{SCRIPT.name}", *args],
        cwd=SCRIPT.parent,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PIP_NO_INDEX": "1", "PIP_CONFIG_FILE": os.devnull},
    )


@pytest.mark.parametrize(
    ("runtime", "toolkit", "expected", "index"),
    [
        ("12.9", "13.0.1", "", "129"),
        ("13.0", "12.9.1", "", "134"),
        ("13.2", "13.4.2", "", "134"),
        ("13.4", "13.4.2", "", "134"),
        ("13.5", "13.4.2", "", "135"),
        ("", "12.9.1", "", "129"),
        ("", "13.0.1", "", "134"),
        ("", "13.2.1", "", "134"),
        ("", "13.4.2", "", "134"),
        ("", "13.5.0", "", "135"),
        ("13.0", "13.4.2", "13.0", "130"),
        ("14.0", "14.2", "14.0", "140"),
    ],
)
def test_wheel_index(runtime, toolkit, expected, index):
    result = run_helper('cuda_wheel_index "$@"', runtime, toolkit, expected)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == index


@pytest.mark.parametrize(
    ("runtime", "expected"), [("", "13.0"), ("13.0", "13.4"), ("cu130", "cu130")]
)
def test_explicit_runtime_must_match_imported_torch(runtime, expected):
    result = run_helper('cuda_wheel_index "$@"', runtime, "13.4", expected)
    assert result.returncode != 0
    assert "Expected Torch CUDA" in result.stderr


def test_requirements_leave_index_for_source_builds(tmp_path: Path):
    requirements = tmp_path / "cuda requirements.txt"
    requirements.write_text("pip\n")
    report = tmp_path / "pip report.json"
    result = run_helper(
        """
        # Exercise real pip without sleeping between failed attempts.
        sleep() { :; }
        install_cuda_requirements "$1" 140 --dry-run --no-cache-dir --report "$2"
        bash -c 'echo "$PIP_EXTRA_INDEX_URL"'
        """,
        str(requirements),
        str(report),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(report.read_text())["install"] == []
    assert result.stdout.strip().endswith("https://download.pytorch.org/whl/cu140")


def test_jit_cache_rejects_missing_pin_after_chdir(tmp_path: Path):
    requirements = tmp_path / "cuda.txt"
    requirements.write_text("torch==2.16.0\n")
    result = run_helper(
        """
        cd "$1"
        install_flashinfer_jit_cache cuda.txt 134
        """,
        str(tmp_path),
    )
    assert result.returncode != 0
    assert "flashinfer-python exact pin not found" in result.stderr
