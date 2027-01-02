"""Exercise the compiled Lean executable, solver and independent model."""

import json
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from reference import replay

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / ".lake/build/bin/samplecheck"
GRID = 1 << 24


def call(*args, code=0, timeout_s=90):
    result = subprocess.run(
        [CLI, *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if result.returncode != code:
        raise AssertionError(
            (result.returncode, result.stdout[-500:], result.stderr[-500:])
        )
    return result.stdout


def compare(test, data):
    x, t, b, k = (data[a] for a in ("weights", "tile", "bits", "k"))
    expected = replay(x, t, b, k)
    for key, value in expected.items():
        test.assertEqual(data[key], value, key)
    test.assertEqual(data["over"], expected["gap"] > data["budget"])


class SearchTest(unittest.TestCase):
    def test_bundled_examples(self):
        for tsv in sorted((ROOT / "examples").glob("*/input.tsv")):
            path = tsv.with_name("result.json")
            data = json.loads(path.read_text())
            compare(self, data)
            got = json.loads(
                call(
                    "replay",
                    data["tile"],
                    data["bits"],
                    data["budget"],
                    data["k"],
                    *data["weights"],
                )
            )
            self.assertEqual(data, {**got, "status": "CERTIFIED"})

    def test_mixed_sizes_precisions_and_edges(self):
        rng = random.Random(75)
        for bits in (24, 25, 26, 32, 40):
            # Use powers of two to construct a normalized binary32 row at every scale.
            weights = [1 << bits]
            while len(weights) < 8:
                w = max(weights)
                weights.remove(w)
                weights.extend([w // 2, w // 2])
            weights[0] -= 1 << (bits - 24)
            weights[1] += 1 << (bits - 24)
            rng.shuffle(weights)
            for tile in (1, 2, 4, 8):
                for k in (1, GRID // 2 - 1, GRID // 2, GRID - 1):
                    compare(
                        self, json.loads(call("replay", tile, bits, 0, k, *weights))
                    )

    def test_rejects_malformed_queries(self):
        for args in [
            (0, 25, 0, 1, 1),
            (2, 25, 0, 0, 1 << 25, 0),
            (3, 25, 0, 1, 1, 1, (1 << 25) - 2),
            (1, 24, 0, GRID, GRID),
            (1, 25, 0, 1, 1 << 24, 1, 1, (1 << 24) - 2),
        ]:
            call("replay", *args, code=1)

    @unittest.skipUnless(shutil.which("z3"), "solver binary required")
    def test_fresh_synthesis_and_rejected_false_proof(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "sat"
            data = json.loads(call("solve", 8, 4, 25, 1, out, 30000))
            self.assertEqual(data["status"], "CERTIFIED")
            self.assertTrue(data["over"])
            compare(self, data)
            self.assertEqual(data, json.loads((out / "result.json").read_text()))
            # Ensure a solver result cannot get certified with a fabricated gap.
            src = (out / "Witness.lean").read_text()
            lhs = f"claim cfg weights {data['k']} {data['observed']} {data['reference']} {data['gap']}"
            self.assertIn(lhs, src)
            fake = out / "FalseClaim.lean"
            fake.write_text(src.replace(lhs, lhs.rsplit(" ", 1)[0] + " 0"))
            bad = subprocess.run(
                ["lake", "env", "lean", fake],
                cwd=ROOT,
                capture_output=True,
                timeout=60,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("error", bad.stdout + bad.stderr)
            call("solve", 8, 4, 25, 1, out, code=1)

    @unittest.skipUnless(shutil.which("z3"), "solver binary required")
    def test_exact_controls(self):
        with tempfile.TemporaryDirectory() as d:
            for mode, bits in (("solve", 24), ("control", 25)):
                out = Path(d) / mode
                self.assertIn("UNSAT", call(mode, 8, 4, bits, 0, out, 10000))
                self.assertFalse((out / "Witness.lean").exists())

    @unittest.skipUnless(shutil.which("z3"), "solver binary required")
    def test_support_is_independent_of_the_grid_budget(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "support"
            case = json.loads(call("support", 8, 8, 25, out))
            self.assertEqual(case["status"], "CERTIFIED_NO_SUPPORT")
            weights = case["weights"]
            coin = case["k"]
            check = replay(weights, 8, 25, coin)
            self.assertTrue(check["fallback"])
            self.assertGreater(weights[check["observed"]], 0)
            self.assertEqual(case["last_positive"], check["observed"])
            self.assertEqual(case["reference"], check["reference"])
            self.assertEqual(case["observed"], len(weights) - 1)
            self.assertEqual(weights[case["observed"]], 0)
            src = out / "input.tsv"
            obs = out / "observed.tsv"
            obs.write_text(f"{src.read_text().rstrip()}\t{case['observed']}\n")
            status = json.loads(call("check", src, obs, GRID, code=2))
            self.assertEqual(status["status"], "NO_SUPPORT")
            self.assertEqual(status["reference"], check["reference"])
            self.assertIn("UNSAT", call("support", 8, 8, 24, Path(d) / "control"))
            call("support", 8, 3, 25, Path(d) / "bad", code=1)

    def test_external_observations(self):
        with tempfile.TemporaryDirectory() as d:
            src, obs = Path(d) / "input.tsv", Path(d) / "out.tsv"
            row = "tie\tprob\t3\t1:549755813888,1:0,1:549755813888\t8388608"
            src.write_text(row + "\n")
            for token, budget, status, rc in [
                (2, 0, "EXACT", 0),
                (0, 0, "OVER", 2),
                (0, 1, "WITHIN", 0),
                (1, 100, "NO_SUPPORT", 2),
                (-1, 100, "INVALID", 2),
            ]:
                obs.write_text(f"{row}\t{token}\n")
                data = json.loads(call("check", src, obs, budget, code=rc))
                self.assertEqual((data["reference"], data["status"]), (2, status))
            for wrong in [
                "",
                row + "\t1,2\n",
                row.replace("8388608", "32") + "\t0\n",
                2 * (row + "\t0\n"),
            ]:
                obs.write_text(wrong)
                call("check", src, obs, 0, code=1)


if __name__ == "__main__":
    unittest.main()
