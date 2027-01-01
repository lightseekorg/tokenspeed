import importlib.util
import json
import sys
import unittest
from pathlib import Path

from reference import replay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.expand import expand


class PhysicalTests(unittest.TestCase):
    def test_preserves_gap_when_zero_padding(self):
        for tsv in sorted((ROOT / "examples").glob("*/input.tsv")):
            file = tsv.with_name("result.json")
            d = json.loads(file.read_text())
            for layout in ("left", "spread", "right"):
                line = expand(d, 1024, layout, 16)
                name, kind, n, weights, coins = line.split("\t")
                xs = []
                for run in weights.split(","):
                    count, num = map(int, run.split(":"))
                    xs.extend([num] * count)
                self.assertEqual((name, kind, len(xs)), (layout, "prob", int(n)))
                self.assertIn(str(d["k"]), coins.split(","))
                got = replay(xs, 1024, 40, d["k"])
                self.assertEqual(got["gap"], d["gap"])
                self.assertEqual(got["fallback"], d["fallback"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class AdapterTests(unittest.TestCase):
    def test_half_open_batch_and_one_candidate(self):
        import torch

        from tools.replay import cdf, measure

        device = torch.device("cpu")
        row = "s\tprob\t3\t1:549755813888,1:0,1:549755813888\t1,8388608,16777215"
        for b in (1, 2, 3):
            self.assertEqual(measure(row, cdf, device, b), row + "\t0,2,2")
        singleton = "z\tprob\t1\t1:1099511627776\t1"
        self.assertEqual(measure(singleton, cdf, device, 1), singleton + "\t0")

    def test_bad_input_or_backend(self):
        import torch

        from tools.replay import cdf, measure

        row = "s\tprob\t2\t1:549755813888,1:549755813888\t1"
        dev = torch.device("cpu")
        with self.assertRaises(ValueError):
            measure(row.replace("549755813888", "1"), cdf, dev, 1)
        with self.assertRaises(ValueError):
            measure(row, lambda p, u: u, dev, 1)
        with self.assertRaises(ValueError):
            measure(row, lambda p, u: torch.tensor([1, 2]), dev, 1)


if __name__ == "__main__":
    unittest.main()
