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


def route_unit_tests(
    matrix: dict, backend_1gpu: str, backend_2gpu: str, b200_runner_label: str
) -> tuple[dict, dict]:
    backends = {1: backend_1gpu, 2: backend_2gpu}
    for gpus, backend in backends.items():
        if backend not in {"b200", "gb200"}:
            raise ValueError(f"unsupported {gpus}-GPU UT backend: {backend!r}")
    runners = {f"{b200_runner_label.rstrip('-')}-{gpus}gpu": gpus for gpus in backends}
    local, packed = [], {1: [], 2: []}
    for entry in matrix["include"]:
        gpus = runners.get(entry["runner"])
        if (
            backends.get(gpus) == "gb200"
            and entry["type"] == "ut"
            and entry.get("workflow_stage") == "unit-test"
        ):
            # Slurm executes the declared label, without the ARC family alias.
            packed[gpus].append({**entry, "runner": f"b200-{gpus}gpu"})
        else:
            local.append(entry)
    groups = [
        {
            "name": f"ut-{gpus}gpu-pack-{index // (4 // gpus) + 1}",
            "tasks": tasks[index : index + 4 // gpus],
        }
        for gpus, tasks in packed.items()
        for index in range(0, len(tasks), 4 // gpus)
    ]
    return {"include": local}, {"include": groups}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-1gpu", required=True, choices=("b200", "gb200"))
    parser.add_argument("--backend-2gpu", required=True, choices=("b200", "gb200"))
    parser.add_argument("--b200-runner-label", required=True)
    args = parser.parse_args()
    local, packed = route_unit_tests(
        json.load(sys.stdin),
        args.backend_1gpu,
        args.backend_2gpu,
        args.b200_runner_label,
    )
    for name, matrix in (("unit", local), ("gb200_unit", packed)):
        print(f"{name}_matrix={json.dumps(matrix, separators=(',', ':'))}")
        print(f"{name}_has_tasks={str(bool(matrix['include'])).lower()}")


if __name__ == "__main__":
    main()
