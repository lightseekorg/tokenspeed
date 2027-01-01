"""Cross-check the finite geometric law and paired-observation certificates."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from test_solver import call

from tools import audit, streams
from tools.problems import M

BASE = {
    "vocab": 1024,
    "active": 128,
    "bits": 7,
    "start": 11,
    "stride": 7,
    "samples": 8192,
    "batch": 128,
    "seed": 891,
    "position": 150,
    "lag": 16,
    "targets": [["triton", "batch", "sequential"]],
    "filters": [[-1, 0.5, 0.0]],
}


def grade(row, code=0):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "stats.jsonl"
        file.write_text(json.dumps(row) + "\n")
        output = call("streams", file, code=code)
        if not code:
            return json.loads(output)


class StreamTests(unittest.TestCase):
    def test_joint_and_sequential_have_different_support(self):
        plan = {
            **BASE,
            "active": 3,
            "bits": 1,
            "filters": [[2, 0.5625, 0.0]],
            "targets": [["flashinfer", "batch", "joint"]],
        }
        (case,) = streams.cases(plan)
        tokens = [[11, 18, 11]] * 8192
        a = streams.counts(plan, case, tokens, 6, joint=True)
        b = streams.counts(plan, case, tokens, 6, joint=False)
        self.assertEqual((a["kept"], grade(a)["outside"]), (2, 0))
        self.assertEqual((b["kept"], grade(b)["outside"]), (1, 8192))
        grade({**a, "joint": False}, code=1)

    def test_reference_contains_explicit_normalized_law(self):
        for k, p, m in [
            (-1, 0.125, 0.0),
            (-1, 0.5, 0.0),
            (64, 0.9, 0.0),
            (2, 0.5625, 0.0),
            (-1, 1.0, 0.875),
            (-1, 1.0, 1.0),
        ]:
            with self.subTest(k=k, p=p, m=m):
                plan = {
                    **BASE,
                    "targets": [["sonic", "batch", "sequential"]],
                    "filters": [[k, p, m]],
                }
                (case,) = streams.cases(plan)
                x = streams.counts(plan, case, [[11, 18, 25]] * plan["samples"], 18)
                weights = [math.exp(-i / 128) for i in range(128 if k == -1 else k)]
                keep = [
                    v
                    for i, v in enumerate(weights)
                    if math.fsum(weights[:i]) * M < streams.grid(p) * math.fsum(weights)
                    and v >= m
                ]
                self.assertEqual(x["kept"], len(keep))
                ref = grade(x)
                for key, prob in (
                    ("firstRange", 1 / math.fsum(keep)),
                    (
                        "repeatRange",
                        math.fsum(w * w for w in keep) / math.fsum(keep) ** 2,
                    ),
                ):
                    lo, hi = ref[key]
                    self.assertLessEqual(lo, prob * 1e6 + 1e-8)
                    self.assertGreaterEqual(hi, prob * 1e6 - 1e-8)
                    self.assertLessEqual(hi - lo, 2)

    def test_cutoff_and_count_validity_are_checked_by_lean(self):
        (case,) = streams.cases(BASE)
        row = streams.counts(BASE, case, [[11, 18, 25]] * 8192, 3)
        for change in [
            {"kept": row["kept"] - 1},
            {"first": 8193},
            {"outside": 24577},
            {"bits": 30},
            {"samples": 0},
        ]:
            with self.subTest(change=change):
                grade({**row, **change}, code=1)

    def test_separates_frequency_and_position_alerts(self):
        (case,) = streams.cases(BASE)
        row = streams.counts(BASE, case, [[11, 18, 25]] * 8192, 3)
        measured = {**row, "first": 200, "adjacent": 4160, "separated": 170}
        result = grade(measured)
        self.assertFalse(result["firstFlag"])
        self.assertTrue(result["adjacentFlag"])
        self.assertFalse(result["separatedFlag"])
        result = grade({**measured, "first": 3400, "adjacent": 169})
        self.assertTrue(result["firstFlag"])
        self.assertFalse(result["adjacentFlag"])

    def test_recompute_counts_from_raw_emissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (case,) = streams.cases(BASE)
            # Stable rank-zero outputs hide the distinction between support
            # and frequency. Include exactly one disallowed token as well.
            rows = [[11, 11, 11] for _ in range(8192)]
            rows[9][-1] = 12
            audit.save(folder / "plan.json", BASE)
            (folder / "tokens.jsonl").write_text(
                audit.encode(
                    {"case": case, "tokens": rows, "device": {"class": "fixture"}}
                )
                + "\n"
            )
            audit.save(folder / "receipt.json", audit.inventory(folder))
            self.assertEqual(streams.finish(folder, folder), 2)
            audit.save(folder / "sha256.json", audit.inventory(folder))
            streams.verify(folder)
            report = audit.load(folder / "report.json")[0]
            self.assertEqual(report["result"]["outside"], 1)
            self.assertIn("support", report["alerts"])
            self.assertIn("adjacent", report["alerts"])
            (folder / "tokens.jsonl").write_text("")
            with self.assertRaises(ValueError):
                streams.verify(folder)

    def test_unsupported_configs_and_missing_observations(self):
        for change in [
            {"batch": 0},
            {"lag": 1},
            {"active": 1500},
            {"filters": [[0, 0.5, 0]]},
            {"filters": [[-1, 0.5, 0.5]]},
            {"targets": [["sonic", "per-request", "sequential"]]},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(streams.cases({**BASE, **change}))
        (case,) = streams.cases(BASE)
        for rows in ([], [[11, 18]] * 8192, [[11, 18, True]] * 8192):
            with self.assertRaises(ValueError):
                streams.counts(BASE, case, rows, 3)
