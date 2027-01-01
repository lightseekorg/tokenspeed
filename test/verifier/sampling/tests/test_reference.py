import unittest

from reference import replay


class ReplayTests(unittest.TestCase):
    def test_exact_coin_boundaries_and_exhaustive_small_grid(self):
        xs = [1 << 22] * 4
        coins = [
            1,
            (1 << 22) - 1,
            1 << 22,
            (1 << 23) - 1,
            1 << 23,
            (3 << 22) - 1,
            3 << 22,
            (1 << 24) - 1,
        ]
        for k in coins:
            result = replay(xs, 2, 24, k)
            expected = min(k // (1 << 22), 3)
            self.assertEqual(result["reference"], expected)
            self.assertEqual(result["observed"], expected)
            self.assertFalse(result["fallback"])

    def test_rounding_can_lose_a_positive_prefix_increment(self):
        xs = [1 << 24, 1, (1 << 24) - 1]
        result = replay(xs, 1, 25, 1 << 23)
        self.assertEqual(result["reference"], 1)
        self.assertEqual(result["observed"], 2)
        self.assertEqual(result["gap"], 1)

    def test_lost_flag_tracks_the_selected_block_scan(self):
        xs = [16758990, 2182, 16043, 2, 1, 1, 16777212, 1]
        result = replay(xs, 8, 25, 8388608)
        self.assertTrue(result["lost"])
        self.assertFalse(result["fallback"])
        self.assertEqual(
            (result["reference"], result["observed"], result["gap"]), (3, 6, 2)
        )

    def test_rejects_rounded_total_that_is_not_one(self):
        xs = [1 << 24, 1, 1, (1 << 24) - 2]
        with self.assertRaisesRegex(ValueError, "rounded block total"):
            replay(xs, 1, 25, 1)

    def test_last_positive_weight_fallback(self):
        xs = [0, 0, 16759668, 17525, 16777215, 2, 21, 1]
        result = replay(xs, 4, 25, 16777214)
        self.assertEqual(
            (result["reference"], result["observed"], result["gap"]), (6, 7, 2)
        )
        self.assertTrue(result["fallback"])
        self.assertTrue(result["lost"])

    def test_invalid_inputs(self):
        valid = ([1 << 23, 1 << 23], 1, 24, 1)
        bad = [
            (([1], 1, 24, 1), "sum"),
            (([1 << 23, (1 << 23) - 1], 1, 24, 1), "sum"),
            (([1 << 23, 1 << 23], 3, 24, 1), "power"),
            (([1 << 23, 1 << 23, 0], 2, 24, 1), "divide"),
            (([1 << 23, 1 << 23], 1, 23, 1), "bits"),
            (([1 << 23, 1 << 23], 1, 24, 0), "coin"),
            (([1 << 23, 1 << 23], 1, 24, 1 << 24), "coin"),
            (([True, (1 << 24) - 1], 1, 24, 1), "integer"),
        ]
        self.assertEqual(replay(*valid)["reference"], 0)
        for args, _reason in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                replay(*args)

    def test_rejects_inexact_binary32_weight(self):
        xs = [1, 1, (1 << 40) - 2]
        with self.assertRaises(ValueError):
            replay(xs, 1, 40, 1)


if __name__ == "__main__":
    unittest.main()
