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

"""Check the scheduler core before the final link can discard test counters."""

import argparse
import json
import subprocess
from pathlib import Path

_COUNTERS = (
    "CacheCoordinator::refreshBoundaryRoutesImpl<true>",
    "KvEventPrefixView::applyMutationsImpl<true>",
    "StorageQueries::missingStorageKeysImpl<true>",
)


def check_build(build_dir: Path, mode: str) -> None:
    expect_counters = mode == "test"
    commands = json.loads((build_dir / "compile_commands.json").read_bytes())
    core = [
        entry
        for entry in commands
        if "CMakeFiles/tokenspeed_scheduler_core.dir/" in entry["command"]
    ]
    if not core:
        raise SystemExit(f"No scheduler core compile commands in {build_dir}")
    for entry in core:
        if ("-DTOKENSPEED_SCHEDULER_TESTING" in entry["command"]) != expect_counters:
            raise SystemExit(
                f"Unexpected TOKENSPEED_SCHEDULER_TESTING setting for {entry['file']} in {mode} build"
            )

    # The engine adds the scheduler as a CMake subdirectory.
    archive_dir = build_dir / "scheduler" if mode == "embedded" else build_dir
    archive = archive_dir / "libtokenspeed_scheduler_core.a"
    symbols = subprocess.check_output(
        ["nm", "-C", "--defined-only", archive], text=True
    )
    # An empty or stripped archive cannot establish that counters are absent.
    for entry_point in (
        "CacheCoordinator::RefreshBoundaryRoutes(",
        "KvEventPrefixView::ApplyMutations(",
    ):
        if entry_point not in symbols:
            raise SystemExit(f"Missing {entry_point} in {archive}")
    for counter in _COUNTERS:
        if (counter in symbols) != expect_counters:
            problem = "Missing" if expect_counters else "Unexpected"
            raise SystemExit(f"{problem} {counter} in {archive}")
    print(f"Verified {mode} scheduler instrumentation in {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("standalone", "embedded", "test"))
    parser.add_argument("build_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    # Cargo can keep multiple release builds under different hashes.
    for build_dir in args.build_dirs:
        check_build(build_dir, args.mode)
