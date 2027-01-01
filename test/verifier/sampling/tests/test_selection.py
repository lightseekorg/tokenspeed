"""Independent numerical checks for boundary experiments."""

import json
import shutil
import struct
import tempfile
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from test_solver import GRID, ROOT, call


def f32(x):
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def bf16(x):
    (word,) = struct.unpack(">I", struct.pack(">f", x))
    rounded = (word + 32767 + ((word >> 16) & 1)) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", rounded))[0]


def masks(case):
    k = case["k"]
    xs = case["values"]
    f = case["family"]
    if f == "topK":

        def ranks(a):
            top = sorted(range(len(a)), key=lambda i: (-a[i], i))[:k]
            return [i in top for i in range(len(a))]

        return ranks(xs), ranks([bf16(x / GRID) for x in xs])
    if f == "topP":
        assert sum(xs) == 2 * GRID and xs == sorted(xs, reverse=True)
        prefix = Fraction()
        rounded = 0.0
        ref = []
        variant = []
        for x in xs:
            ref.append(x > 0 and prefix < Fraction(k, GRID))
            variant.append(x > 0 and rounded < k / GRID)
            prefix += Fraction(x, 2 * GRID)
            rounded = f32(rounded + x / (2 * GRID))
        return ref, variant
    if f == "minP":
        assert sum(xs) == GRID
        threshold = Fraction(k * max(xs), GRID * GRID)
        return tuple(
            [x > 0 and Fraction(x, GRID) >= cut for x in xs]
            for cut in (threshold, f32(threshold))
        )
    if f == "gumbel":
        ratio, den = case["params"]

        def race(floor):
            a, b = [max(Decimal(x) / GRID, floor) for x in (k, xs[0])]
            left = Decimal(ratio).ln() - (-a.ln()).ln()
            right = -(-b.ln()).ln()
            return [left >= right, left < right]

        with localcontext() as ctx:
            ctx.prec = 65
            return race(Decimal(0)), race(Decimal(1) / den)
    raise ValueError(f)


class SelectionTests(unittest.TestCase):
    def check_case(self, case):
        self.assertEqual(case["status"], "CERTIFIED_SENSITIVITY")
        ref, variant = masks(case)
        self.assertNotEqual(ref, variant)
        self.assertEqual(case["reference"], ref)
        self.assertEqual(case["variant"], variant)

    def test_archived_boundaries(self):
        for profile in ("topk", "topp", "minp", "gumbel"):
            with self.subTest(profile=profile):
                self.check_case(
                    json.loads(
                        (ROOT / "examples" / profile / "result.json").read_text()
                    )
                )

    @unittest.skipUnless(shutil.which("z3"), "solver required")
    def test_fresh_boundaries(self):
        with tempfile.TemporaryDirectory() as td:
            for args in [
                ("topk", 4, 2),
                ("topp", 4),
                ("minp", 3, 12582912),
                ("gumbel", 2, 10000000),
            ]:
                with self.subTest(args=args):
                    out = Path(td) / args[0]
                    self.check_case(json.loads(call(*args, out)))

    @unittest.skipUnless(shutil.which("z3"), "solver required")
    def test_controls(self):
        with tempfile.TemporaryDirectory() as td:
            for args in [("minp", 4, GRID // 2), ("gumbel", 2, GRID)]:
                self.assertIn("UNSAT", call(*args, Path(td) / args[0]))

    def test_bad_shape_or_cutoff(self):
        with tempfile.TemporaryDirectory() as td:
            for args in [
                ("topk", 2, 0),
                ("topp", 1),
                ("minp", 2, GRID + 1),
                ("gumbel", 0, 100),
            ]:
                call(*args, Path(td) / args[0], code=1)


if __name__ == "__main__":
    unittest.main()
