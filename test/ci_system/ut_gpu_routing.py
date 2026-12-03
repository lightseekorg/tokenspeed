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
            "b200_matrix": {
                "include": [
                    {**task, "runner": f"{b200_runner_label.rstrip('-')}-{gpus}gpu"}
                    for task in tasks[index : index + 4 // gpus]
                ]
            },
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
    parser.add_argument("--gb200-dispatchers", type=int, default=0)
    parser.add_argument("--gb300-dispatchers", type=int, default=0)
    parser.add_argument("--b200-packs", type=int, default=0)
    parser.add_argument("--run-id", type=int, default=0)
    args = parser.parse_args()
    local, packed = route_unit_tests(
        json.load(sys.stdin),
        args.backend_1gpu,
        args.backend_2gpu,
        args.b200_runner_label,
    )
    packed["include"] = route_pack_dispatchers(
        packed["include"],
        args.gb200_dispatchers,
        args.gb300_dispatchers,
        args.b200_packs,
        args.run_id,
    )
    for name, matrix in (("unit", local), ("gb200_unit", packed)):
        print(f"{name}_matrix={json.dumps(matrix, separators=(',', ':'))}")
        print(f"{name}_has_tasks={str(bool(matrix['include'])).lower()}")


def route_pack_dispatchers(
    packs: list[dict], gb200: int, gb300: int, b200: int = 0, run_id: int = 0
) -> list[dict]:
    # Prefer packs that cannot get a GB200 dispatcher. If dispatchers are free
    # but compute nodes are full, the candidates discover that on GB200 first.
    # Bound candidates too: excess packs must not queue behind borrowed work.
    slots = min(max(gb300, 0), 2)
    b200_slots = min(max(b200, 0), 4)
    first = min(max(gb200, 0), max(len(packs) - slots - b200_slots, 0))
    # Keep overflow candidates bounded. Small matrices may try both backends;
    # larger matrices assign the GB300 allowance before the B200 candidates.
    b200_first = max(first, min(first + slots, len(packs) - b200_slots))
    return [
        {
            **pack,
            "try_gb200": index < gb200,
            "try_gb300": first <= index < first + slots,
            "try_b200": b200_first <= index < b200_first + b200_slots,
            "b200_slot": (run_id + index) % 4,
        }
        for index, pack in enumerate(packs)
    ]


if __name__ == "__main__":
    main()
