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

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).with_name("install_rustup.sh")

# Attempt 1 breaks inside the transfer, attempt 2 gets an installer that fails,
# attempt 3 works. FAIL_ALWAYS breaks every transfer.
FAKE_CURL = """#!/bin/bash
echo called >> "${LOG}/curl"
while [ "$1" != "--output" ]; do shift; done
echo 'echo "$*" >> "${LOG}/installer"' > "$2"
calls=$(wc -l < "${LOG}/curl")
if [ "${calls}" -eq 1 ] || [ -n "${FAIL_ALWAYS:-}" ]; then exit 56; fi
if [ "${calls}" -eq 2 ]; then echo 'exit 1' >> "$2"; fi
"""


def run_install(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"curl": FAKE_CURL, "sleep": "#!/bin/bash\n"}.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    return subprocess.run(
        ["bash", str(SCRIPT), "--default-toolchain", "stable"],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "LOG": str(tmp_path),
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            **env,
        },
    )


def test_retries_a_broken_download_and_a_failed_installer(tmp_path: Path):
    result = run_install(tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "curl").read_text().splitlines() == ["called"] * 3
    # The file of the broken transfer never ran.
    args = "-y --profile minimal --default-toolchain stable"
    assert (tmp_path / "installer").read_text().splitlines() == [args] * 2


def test_fails_after_the_last_attempt(tmp_path: Path):
    result = run_install(tmp_path, FAIL_ALWAYS="1")
    assert result.returncode == 1
    assert len((tmp_path / "curl").read_text().splitlines()) == 5
    assert not (tmp_path / "installer").exists()
