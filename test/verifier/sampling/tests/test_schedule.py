"""Exercise schedule simulation and synthesis through the compiled CLI."""

import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from test_solver import call

BASE_PLAN = {
    "size": 8,
    "tile": 4,
    "bits": 25,
    "input": "fp32",
    "cast": "fp32",
    "reduce": "fp32",
    "scan": "fp32",
    "reduction": "tree",
    "prefix": "linear",
    "target": "unit",
    "fallback": "last_positive",
    "budget": 1,
}


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def round_format(value, fmt):
    if fmt == "fp32":
        return struct.unpack("<f", struct.pack("<f", value))[0]
    if fmt == "fp16":
        return struct.unpack("<e", struct.pack("<e", value))[0]
    if fmt == "bf16":
        word = struct.unpack("<I", struct.pack("<f", value))[0]
        word = (word + 0x7FFF + ((word >> 16) & 1)) & 0xFFFF0000
        return struct.unpack("<f", struct.pack("<I", word))[0]
    raise AssertionError(fmt)


def tree_sum(values, fmt):
    level = list(values)
    while len(level) > 1:
        level = [
            round_format(level[i] + level[i + 1], fmt)
            if i + 1 < len(level)
            else level[i]
            for i in range(0, len(level), 2)
        ]
    return level[0] if level else round_format(0, fmt)


def schedule_reference(plan, row):
    xs, k = row["weights"], row["k"]
    scale = 1 << plan["bits"]
    weights = [round_format(x / scale, plan["cast"]) for x in xs]
    masses = []
    for start in range(0, len(xs), plan["tile"]):
        values = [
            round_format(x, plan["reduce"])
            for x in weights[start : start + plan["tile"]]
        ]
        if plan["reduction"] == "tree":
            masses.append(tree_sum(values, plan["reduce"]))
        else:
            total = round_format(0, plan["reduce"])
            for value in values:
                total = round_format(total + value, plan["reduce"])
            masses.append(total)

    total = round_format(0, plan["reduce"])
    for mass in masses:
        total = round_format(total + mass, plan["reduce"])
    target = round_format(k / (1 << 24), "fp32")
    if plan["target"] == "scaled":
        target = round_format(target * total, "fp32")

    base = round_format(0, plan["reduce"])
    selected = max(i for i, v in enumerate(masses) if v > 0)
    before = []
    for tile_index, mass in enumerate(masses):
        before.append(base)
        after = round_format(base + mass, plan["reduce"])
        if after > target:
            selected = tile_index
            break
        base = after

    start = selected * plan["tile"]
    stop = min(start + plan["tile"], len(xs))
    base = round_format(before[selected], plan["scan"])
    cast_weights = [round_format(x, plan["scan"]) for x in weights[start:stop]]
    observed = None
    for offset in range(len(cast_weights)):
        prefix_values = cast_weights[: offset + 1]
        if plan["prefix"] == "tree":
            prefix = tree_sum(prefix_values, plan["scan"])
        else:
            prefix = round_format(0, plan["scan"])
            for value in prefix_values:
                prefix = round_format(prefix + value, plan["scan"])
        prefix = round_format(base + prefix, plan["scan"])
        if weights[start + offset] > 0 and prefix > target:
            observed = start + offset
            break
    fallback = observed is None
    if fallback:
        if plan["fallback"] == "row_end":
            observed = len(xs) - 1
        else:
            observed = max(i for i in range(start, stop) if weights[i] > 0)

    exact_prefix = 0
    reference = len(xs) - 1
    for i, weight in enumerate(xs):
        exact_prefix += weight
        if exact_prefix * (1 << 24) > k * scale:
            reference = i
            break
    low = sum(xs[:observed])
    high = low + xs[observed]

    def ceil(n, d):
        return (n + d - 1) // d

    gap = max(
        0,
        ceil(low * (1 << 24), scale) - k,
        k + 1 - ceil(high * (1 << 24), scale),
    )
    if xs[observed] == 0:
        status = "NO_SUPPORT"
    elif gap > plan["budget"]:
        status = "OVER"
    elif observed == reference:
        status = "EXACT"
    else:
        status = "WITHIN"
    return {
        "observed": observed,
        "reference": reference,
        "gap": gap,
        "fallback": fallback,
        "status": status,
    }


class ScheduleTests(unittest.TestCase):
    def simulate(self, plan, rows, code=0):
        with tempfile.TemporaryDirectory() as td:
            plan_path = Path(td) / "plan.json"
            rows_path = Path(td) / "rows.jsonl"
            write_json(plan_path, plan)
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = call("simulate", plan_path, rows_path, code=code)
            if code:
                return output
            result = [json.loads(line) for line in output.splitlines()]
            self.assertEqual(len(result), len(rows))
            return result

    def test_simulation_matches_independent_reference(self):
        cases = [
            (
                {**BASE_PLAN, "size": 5, "tile": 3},
                {"weights": [1 << 24, 0, 1 << 24, 0, 0], "k": 1 << 23},
            ),
            (
                {
                    **BASE_PLAN,
                    "size": 7,
                    "tile": 3,
                    "input": "fp16",
                    "cast": "bf16",
                    "reduce": "fp16",
                    "scan": "bf16",
                    "reduction": "linear",
                    "prefix": "tree",
                    "target": "scaled",
                    "fallback": "row_end",
                },
                {
                    "weights": [1 << 23, 1 << 23, 0, 1 << 23, 1 << 23, 0, 0],
                    "k": 1 << 22,
                },
            ),
            (
                {
                    **BASE_PLAN,
                    "size": 5,
                    "tile": 5,
                    "reduction": "tree",
                    "prefix": "linear",
                    "fallback": "row_end",
                },
                {"weights": [33554428, 1, 1, 2, 0], "k": 16777215},
            ),
            (
                {**BASE_PLAN, "size": 8, "tile": 4, "reduction": "linear"},
                {
                    "weights": [1 << 23, 1 << 23, 1 << 23, 1 << 23, 0, 0, 0, 0],
                    "k": 1 << 22,
                },
            ),
        ]
        for plan, row in cases:
            with self.subTest(plan=plan, row=row):
                result = self.simulate(plan, [row])[0]
                for key, expected in schedule_reference(plan, row).items():
                    self.assertEqual(result[key], expected, key)
        self.assertEqual(schedule_reference(*cases[2])["status"], "NO_SUPPORT")

    def test_one_hot_is_valid(self):
        row = {"weights": [1 << 25, 0, 0, 0, 0, 0, 0, 0], "k": 1}
        result = self.simulate(BASE_PLAN, [row])[0]
        for key, expected in schedule_reference(BASE_PLAN, row).items():
            self.assertEqual(result[key], expected, key)

    def test_rejects_invalid_plans_and_rows(self):
        row = {"weights": [1 << 24, 1 << 24, 0, 0, 0, 0, 0, 0], "k": 1}
        bad_plans = [
            {key: value for key, value in BASE_PLAN.items() if key != "scan"},
            {**BASE_PLAN, "size": 0},
            {**BASE_PLAN, "tile": 0},
            {**BASE_PLAN, "tile": 9},
            {**BASE_PLAN, "bits": 23},
            {**BASE_PLAN, "bits": 41},
            {**BASE_PLAN, "budget": -1},
            {**BASE_PLAN, "reduce": "fp64"},
        ]
        for plan in bad_plans:
            with self.subTest(plan=plan):
                self.simulate(plan, [row], code=1)

        bad_rows = [
            {"weights": [1 << 24], "k": 1},
            {"weights": [1 << 24, 1 << 24, 0, 0, 0, 0, 0, 0], "k": 0},
            {"weights": [1 << 24, 1 << 24, 0, 0, 0, 0, 0, 0], "k": 1 << 24},
            {"weights": [1 << 24, 1 << 24, 0, 0, 0, 0, 0, 1], "k": 1},
            {"weights": [1 << 24, 1 << 24, 0, 0, 0, 0, 0, 0]},
        ]
        for bad_row in bad_rows:
            with self.subTest(row=bad_row):
                self.simulate(BASE_PLAN, [bad_row], code=1)

        fp16_plan = {**BASE_PLAN, "input": "fp16"}
        self.simulate(
            fp16_plan,
            [{"weights": [1, (1 << 25) - 1, 0, 0, 0, 0, 0, 0], "k": 1}],
            code=1,
        )

    @unittest.skipUnless(shutil.which("z3"), "solver binary required")
    def test_synthesis_and_exact_grid_control(self):
        plan = {
            **BASE_PLAN,
            "tile": 8,
            "reduction": "tree",
            "prefix": "linear",
            "target": "unit",
            "fallback": "row_end",
            "budget": 0,
        }
        with tempfile.TemporaryDirectory() as td:
            plan_path = Path(td) / "plan.json"
            out = Path(td) / "synthesis"
            write_json(plan_path, plan)
            # Z3 needs 220-490 s on the hosts measured; it returns at the first model.
            data = json.loads(
                call("synthesize", plan_path, out, 1800000, timeout_s=1860)
            )
            self.assertEqual(data["status"], "CERTIFIED")
            for key in ("weights", "k", "observed", "reference", "gap"):
                self.assertIn(key, data)
            self.assertEqual(len(data["weights"]), 8)
            self.assertEqual(sum(data["weights"]), 1 << 25)
            self.assertIn(data["observed"], range(8))
            self.assertIn(data["reference"], range(8))

            control = {**plan, "bits": 24}
            control_path = Path(td) / "control-plan.json"
            control_out = Path(td) / "exact-grid-control"
            write_json(control_path, control)
            self.assertIn("UNSAT", call("synthesize", control_path, control_out))


if __name__ == "__main__":
    unittest.main()
