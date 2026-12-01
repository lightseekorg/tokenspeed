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

"""Route an already filtered unit-test matrix to B200 or packed GB200 jobs."""

import argparse
import json
import sys


def route_unit_tests(matrix: dict, backend: str, b200_runner: str) -> tuple[dict, dict]:
    if backend not in {"b200", "gb200"}:
        raise ValueError(f"unsupported 1-GPU UT backend: {backend!r}")
    local, packed = [], []
    for entry in matrix["include"]:
        if (
            backend == "gb200"
            and entry["type"] == "ut"
            and entry.get("workflow_stage") == "unit-test"
            and entry["runner"] == b200_runner
        ):
            # Slurm executes the declared label, without the ARC family alias.
            packed.append({**entry, "runner": "b200-1gpu"})
        else:
            local.append(entry)
    groups = [
        {"name": f"ut-1gpu-pack-{index // 4 + 1}", "tasks": packed[index : index + 4]}
        for index in range(0, len(packed), 4)
    ]
    return {"include": local}, {"include": groups}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("b200", "gb200"))
    parser.add_argument("--b200-runner", required=True)
    args = parser.parse_args()
    local, packed = route_unit_tests(
        json.load(sys.stdin), args.backend, args.b200_runner
    )
    for name, matrix in (("unit", local), ("gb200_unit", packed)):
        print(f"{name}_matrix={json.dumps(matrix, separators=(',', ':'))}")
        print(f"{name}_has_tasks={str(bool(matrix['include'])).lower()}")


if __name__ == "__main__":
    main()
