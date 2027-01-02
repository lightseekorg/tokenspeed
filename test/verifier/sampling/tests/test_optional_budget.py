"""Behavioral coverage for optional sampling-error budgets."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools import audit
from tools.adapters import MASS
from tools.distribution import assess_counts
from tools.problems import nearest, problem, validate
from tools.rounding import explain

ROOT = Path(__file__).resolve().parents[1]
M = 1 << 24
D = 1 << 40


class OptionalBudgetTest(unittest.TestCase):
    def test_validation_accepts_omitted_or_null_budget(self):
        configs = json.loads((ROOT / "plans/cpu.json").read_text())
        for config in configs:
            for value in ("omitted", None):
                candidate = dict(config)
                if value == "omitted":
                    candidate.pop("budget")
                else:
                    candidate["budget"] = None
                with self.subTest(kind=config["algorithm"]["name"], budget=value):
                    self.assertIsNone(validate(candidate))

    def test_validation_rejects_malformed_explicit_budgets(self):
        config = json.loads((ROOT / "plans/cpu.json").read_text())[0]
        for budget in ({}, {"tv_ppm": 1}, {"grid": -1}, {"grid": 1, "extra": 0}):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                validate({**config, "budget": budget})
        self.assertIsNone(validate({**config, "budget": {"grid": 0}}))

    @staticmethod
    def archive(folder, grid, rows, runs=None):
        src = folder.parent / f"source-{folder.name}.tsv"
        obs = folder.parent / f"observed-{folder.name}.tsv"
        source, observed = [], []
        runs = runs or f"1:{D // 2},1:{D // 2}"
        width = len(runs.split(","))
        for label, coin, token in rows:
            question = f"{label}\tprob\t{width}\t{runs}\t{coin}"
            source.append(question)
            observed.append(f"{question}\t{token}")
        src.write_text("\n".join(source) + "\n")
        obs.write_text("\n".join(observed) + "\n")
        audit.archived(src, obs, folder, grid, "fixture")

    def test_budgetless_archive_reports_actual_worst_without_verdicts(self):
        # Half-half probabilities make the expected ID 0 below the midpoint and
        # 1 at or above it. The middle case exercises the exact tie.
        rows = [("low", M // 8, 1), ("tie", M // 2, 0), ("high", 7 * M // 8, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "explore"
            self.archive(folder, None, rows)
            self.assertEqual(audit.finish(folder), 0)
            report = json.loads((folder / "report.json").read_text())
            group = report["groups"][0]
            self.assertEqual(group["mode"], "explore")
            self.assertIsNone(group["budget"])
            self.assertEqual(group["worst"]["grid"]["value"], 3 * M // 8 + 1)
            self.assertEqual(group["worst"]["grid"]["index"], 2)
            self.assertEqual(group["worst"]["grid"]["rounding"]["status"], "EXACT_SUMS")
            self.assertEqual(group["results"]["DEVIATION"], 3)
            self.assertNotIn("OVER", group["results"])
            self.assertNotIn("WITHIN", group["results"])
            audit.verify(folder)

    def test_explicit_zero_budget_still_fails_for_supported_deviation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "strict"
            self.archive(folder, 0, [("off", M // 8, 1)])
            self.assertEqual(audit.finish(folder), 2)

    def test_budgetless_hard_failures_count_without_entering_numeric_maximum(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "hard"
            # The first row has zero reference mass at ID 1. The second ID is
            # outside the vocabulary. Neither is a numeric supported deviation.
            rows = [("zero-weight", M // 8, 1), ("invalid-id", M // 8, 2)]
            self.archive(folder, None, rows, f"1:{D},1:0")
            self.assertEqual(audit.finish(folder), 2)
            group = json.loads((folder / "report.json").read_text())["groups"][0]
            self.assertGreaterEqual(group["results"].get("NO_SUPPORT", 0), 1)
            self.assertGreaterEqual(group["results"].get("INVALID", 0), 1)
            self.assertIsNone(group["worst"]["grid"])

    def test_budgetless_counts_keep_bounds_without_threshold_verdict(self):
        stats = assess_counts(
            [1, 1], [8, 8], tv_ppm=None, alpha_ppm=10_000, comparisons=1
        )
        self.assertEqual(stats["status"], "MEASURED")
        self.assertLessEqual(stats["lower_ppm"], stats["tv_ppm"])
        self.assertGreaterEqual(stats["upper_ppm"], stats["tv_ppm"])
        unsupported = assess_counts(
            [1, 0], [8, 1], tv_ppm=None, alpha_ppm=10_000, comparisons=1
        )
        self.assertEqual(unsupported["status"], "NO_SUPPORT")

    def test_nearest_even_and_fp32_threshold(self):
        self.assertEqual(nearest(M + 1), M)
        self.assertEqual(nearest(M + 3), M + 4)
        self.assertEqual(nearest(MASS, 2), MASS // 2)
        # A drop of 2^-16 puts the largest probability just below the
        # threshold in real arithmetic, but equal to it after rounding.
        q = problem(
            "logit_topp_all", [[1, 1], [1, 1 + (MASS >> 16)]], param=M // 2 + 64
        )
        rec = {"problem": q, "ids": [0], "mass": [MASS]}
        result = explain({}, rec, {"status": "DEVIATION"})
        self.assertEqual(result["status"], "SOFTMAX_COMPATIBLE")
        self.assertEqual(result["softmax_fp32"][0][1] * M, q["param"] * MASS)
        self.assertEqual(
            explain({}, rec, {"status": "NO_SUPPORT"})["status"], "STRUCTURAL"
        )

    def test_fixed_row_has_an_attained_maximum_or_a_hard_violation(self):
        folder = ROOT / "examples/grid"
        plan = audit.load(folder / "plan.json")
        del plan["budget"]
        weights = audit.load(folder / "weights.json")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            desc = root / "plan.json"
            audit.save(desc, plan)
            audit.lean("cover", desc, folder / "weights.json", root / "proof")
            bound = audit.load(root / "proof/result.json")
            self.assertEqual((bound["coins"], bound["max_grid"]), (M - 1, 1))
            row = {"weights": weights, "k": bound["k"]}
            (root / "row.json").write_text(audit.encode(row) + "\n")
            observed = json.loads(
                audit.lean("simulate", desc, root / "row.json").stdout
            )
            self.assertEqual(observed["gap"], bound["max_grid"])
            self.assertEqual(observed["status"], "DEVIATION")
            cfg = audit.load(ROOT / "plans/cpu.json")[0]
            cfg["algorithm"]["schedule"].update(
                target="scaled", fallback="last_positive"
            )
            q = problem("cdf", [[1, w << 15] for w in weights], coins=[bound["k"]])
            rec = {"problem": q, "ids": [observed["observed"]], "mass": []}
            self.assertEqual(explain(cfg, rec, observed)["status"], "DECLARED_MATCH")
            audit.save(
                root / "bad.json", {**plan, "fallback": "row_end", "budget": None}
            )
            res = audit.lean(
                "cover",
                root / "bad.json",
                folder / "weights.json",
                root / "bad",
                allowed=(2,),
            )
            self.assertEqual(json.loads(res.stdout)["verdict"], "NO_SUPPORT")

    @unittest.skipUnless(shutil.which("z3"), "Z3 is needed for guided search")
    def test_budgetless_synthesis_and_replay(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = audit.load(ROOT / "examples/grid/plan.json")
            del plan["budget"]
            audit.save(root / "p.json", {**plan, "target": "unit"})
            # Z3 needs about 23 s on some aarch64 hosts; leave a wide margin.
            audit.lean("synthesize", root / "p.json", root / "first", 120000, 17)
            result = audit.load(root / "first/result.json")
            self.assertEqual(result["verdict"], "DEVIATION")
            self.assertGreater(result["gap"], 0)
            audit.lean("reprove", root / "first", root / "second")
            self.assertEqual(result, audit.load(root / "second/result.json"))


if __name__ == "__main__":
    unittest.main()
