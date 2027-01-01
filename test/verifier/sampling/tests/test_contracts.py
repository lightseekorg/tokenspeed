"""Behavioral tests for samplecheck's JSON measurement contracts."""

import json
import tempfile
import unittest
from pathlib import Path

from test_solver import call

from tools.distribution import assess_counts

D = 1 << 40
M = 1 << 24


def record(
    kind,
    weights,
    *,
    param=0,
    coins=(),
    ids=(),
    mass=(),
    grid=M,
    tv_ppm=1_000_000,
    chain=(),
):
    return {
        "problem": {
            "kind": kind,
            "weights": weights,
            "param": param,
            "coins": list(coins),
            "chain": list(chain),
        },
        "ids": list(ids),
        "mass": list(mass),
        "grid": grid,
        "tv_ppm": tv_ppm,
    }


def step(p, q, draft, coin):
    return {"p": p, "q": q, "draft": draft, "coin": coin}


class ContractTests(unittest.TestCase):
    def grade(self, *records, code=0):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            return [
                json.loads(line) for line in call("grade", path, code=code).splitlines()
            ]

    def test_cdf_exact_and_rounded_boundary(self):
        weights = [[1, D // 2], [1, D // 2]]
        good, bad = self.grade(
            record("cdf", weights, coins=[500_000], ids=[0]),
            record("cdf", weights, coins=[1], ids=[1], grid=100),
            code=2,
        )
        self.assertEqual(
            good, {"status": "EXACT", "expected": [0], "gap": 0, "tv_ppm": 0}
        )
        self.assertEqual(bad["status"], "OVER")

    def test_small_exhaustive_cdf_strict_boundaries(self):
        cases = []
        expected = []
        for a in range(5):
            for b in range(5 - a):
                for c in range(5 - a - b):
                    d = 4 - a - b - c
                    counts = [a, b, c, d]
                    weights = [[1, count * D // 4] for count in counts]
                    for coin in (1, M // 4, M // 2, 3 * M // 4, M - 1):
                        target = coin * D // M
                        cumulative = 0
                        selected = 3
                        for index, count in enumerate(counts):
                            cumulative += count * D // 4
                            if target < cumulative:
                                selected = index
                                break
                        cases.append(
                            record("cdf", weights, coins=[coin], ids=[selected])
                        )
                        expected.append(selected)
        graded = self.grade(*cases)
        self.assertEqual([g["status"] for g in graded], ["EXACT"] * len(cases))
        self.assertEqual([g["expected"][0] for g in graded], expected)

    def test_filter_selection_and_aligned_mass_tv(self):
        weights = [[1, D // 4], [1, 3 * D // 4]]
        topk, topp, minp = self.grade(
            record("topk", weights, param=1, ids=[1]),
            record("topp", weights, param=750_000, ids=[0, 1], tv_ppm=250_000),
            record(
                "minp",
                [[1, D // 2], [1, D // 2]],
                param=500_000,
                ids=[0, 1],
                mass=[1 << 147, 3 << 147],
                tv_ppm=250_000,
            ),
        )
        self.assertEqual(topk["expected"], [1])
        self.assertEqual(topp["expected"], [1])
        self.assertEqual(topp["status"], "WITHIN")
        self.assertEqual(topp["tv_ppm"], 250_000)
        self.assertEqual(
            minp, {"status": "WITHIN", "expected": [0, 1], "gap": 0, "tv_ppm": 250_000}
        )

    def test_normalization_is_checked_separately(self):
        wrong = record(
            "topk",
            [[2, D // 2]],
            param=2,
            ids=[0, 1],
            mass=[1 << 147, 1 << 147],
            tv_ppm=1,
        )
        result = self.grade(wrong, code=2)[0]
        self.assertEqual(result["tv_ppm"], 0)
        self.assertEqual(result["status"], "BAD_MASS")

    def test_gumbel_omits_zero_weight_lanes_and_counts(self):
        race, measured = self.grade(
            record("gumbel", [[1, 0], [1, 2], [1, 1]], coins=[M - 1, 1], ids=[1]),
            record("counts", [[1, 1], [1, 1], [1, 0]], param=4, ids=[2, 2, 0]),
        )
        self.assertEqual(race["status"], "EXACT")
        self.assertEqual(race["expected"], [1])
        self.assertEqual(measured["status"], "MEASURED")
        self.assertEqual(measured["tv_ppm"], 0)

    def test_rejection_multiple_steps_and_impossible_branch(self):
        p = [[1, D // 4], [1, 3 * D // 4]]
        q = [[1, 3 * D // 4], [1, D // 4]]
        chain = [step(p, q, 0, 1), step(p, q, 1, M - 1)]
        valid, bad_prefix, impossible = self.grade(
            record("reject", p, coins=[M - 1], chain=chain, ids=[0, 1, 1]),
            record("reject", p, coins=[M - 1], chain=chain, ids=[1, 1, 1]),
            record("reject", p, coins=[1], chain=[step(p, p, 0, 1)], ids=[0]),
            code=2,
        )
        self.assertEqual(valid["expected"], [0, 1, 1])
        self.assertEqual(valid["status"], "EXACT")
        self.assertEqual(bad_prefix["status"], "BAD_PREFIX")
        self.assertEqual(impossible["status"], "BAD_BRANCH")

    def test_invalid_and_no_support_exit_two(self):
        weights = [[1, D // 2], [1, D // 2]]
        invalid, unsupported = self.grade(
            record("cdf", weights, coins=[1], ids=[-1]),
            record("cdf", [[1, D], [1, 0]], coins=[1], ids=[1]),
            code=2,
        )
        self.assertEqual(invalid["status"], "INVALID")
        self.assertEqual(unsupported["status"], "NO_SUPPORT")

    def test_distribution_count_assessment(self):
        result = assess_counts(
            [1, 1, 0], [2, 2, 0], tv_ppm=1_000_000, alpha_ppm=50_000, comparisons=1
        )
        self.assertEqual(result["status"], "WITHIN")
        self.assertEqual(result["tv_ppm"], 0)
        with self.assertRaises(ValueError):
            assess_counts([1, 0], [0, 0], tv_ppm=0, alpha_ppm=50_000, comparisons=1)

    def test_threshold_policies_do_not_change_the_observation(self):
        x = [[4, D // 4]]
        row = record("topp", x, param=M // 2, ids=[0, 1, 2, 3], grid=0, tv_ppm=0)
        inclusive = {**row, "problem": {**row["problem"], "kind": "topp_all"}}
        minimum = record(
            "minp",
            [[1, w << 16] for w in (6710883, 5033171, 5033162)],
            param=3 * M // 4,
            ids=[0, 1, 2],
            grid=1,
            tv_ppm=1000,
        )
        rounded = {**minimum, "problem": {**minimum["problem"], "kind": "minp_fp32"}}
        results = self.grade(row, inclusive, minimum, rounded, code=2)
        self.assertEqual(
            [x["status"] for x in results], ["OVER", "EXACT", "OVER", "EXACT"]
        )
        self.assertEqual(results[0]["tv_ppm"], 500000)

    def test_typed_logits_mask_tie_and_unresolved(self):
        unit = 1 << 149
        scores = [[1, 1], [1, 0], [1, 1]]
        ref, top, point, masked = self.grade(
            record("logit_topp", scores, param=M // 2, ids=[0], mass=[unit]),
            record("logit_topk", scores, param=1, ids=[0], mass=[unit]),
            record("logit_cdf", scores, coins=[M // 2], ids=[2]),
            record("logit_cdf", scores, coins=[1], ids=[1]),
            code=2,
        )
        self.assertEqual(
            [ref["expected"], top["expected"], point["expected"]], [[0], [0], [2]]
        )
        self.assertEqual(masked["status"], "NO_SUPPORT")
        unresolved = record(
            "logit_cdf", [[1, 1], [1, unit + 1]] * 2, coins=[M // 2], ids=[2]
        )
        self.assertEqual(self.grade(unresolved, code=3)[0]["status"], "UNRESOLVED")

    def test_inclusive_acceptance_and_strict_rejection(self):
        p = [[2, D // 2]]
        q = [[1, D], [1, 0]]
        case = record(
            "reject",
            p,
            coins=[M // 2],
            chain=[step(p, q, 0, M // 2)],
            ids=[0, 1],
            grid=0,
        )
        target = {**case, "problem": {**case["problem"], "kind": "target"}}
        a, b = self.grade(case, target, code=2)
        self.assertEqual((a["expected"], a["status"]), ([1], "OVER"))
        self.assertEqual((b["expected"], b["status"]), ([0, 1], "EXACT"))

    def test_statistical_decision_is_not_an_equality_test(self):
        def check(x, n=1):
            return assess_counts(
                [1, 1, 0], x, tv_ppm=10000, alpha_ppm=10000, comparisons=n
            )

        self.assertEqual(check([1, 1, 0])["status"], "INCONCLUSIVE")
        self.assertEqual(check([500000, 500000, 0])["status"], "WITHIN")
        self.assertEqual(check([800000, 200000, 0])["status"], "OVER")
        self.assertEqual(check([500000, 500000, 1])["status"], "NO_SUPPORT")
        self.assertGreater(
            check([500000, 500000, 0], 100)["upper_ppm"],
            check([500000, 500000, 0])["upper_ppm"],
        )

    def test_attest_failing_record_and_refuse_passing_observation(self):
        passing = record("cdf", [[1, D // 2], [1, D // 2]], coins=[500_000], ids=[0])
        failing = record(
            "cdf", [[1, D // 2], [1, D // 2]], coins=[1], ids=[1], grid=100
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fail_path = root / "failing.json"
            fail_path.write_text(json.dumps(failing))
            proof_dir = root / "proof"
            call("attest", fail_path, proof_dir)
            self.assertTrue((proof_dir / "Witness.lean").is_file())
            pass_path = root / "passing.json"
            pass_path.write_text(json.dumps(passing))
            call("attest", pass_path, root / "passing-proof", code=1)
            self.assertFalse((root / "passing-proof").exists())


if __name__ == "__main__":
    unittest.main()
