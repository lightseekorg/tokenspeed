"""Behavioral tests for the adaptive event verifier."""

import json
import tempfile
import unittest
from pathlib import Path

from tools import events

SAMPLES = 1024


def triples_independent():
    return [[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(SAMPLES)]


def source_row(name, seed, tokens, **changes):
    return {
        "name": name,
        "identity": {"target": "opaque"},
        "seed": seed,
        "vocab": 4,
        "ids": [0, 1],
        "kind": "probs",
        "units": [2**39, 2**39],
        "tokens": tokens,
        **changes,
    }


def write_source(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class EventTests(unittest.TestCase):
    def test_independent_balanced_triples_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "train.jsonl"
            folder = root / "run"
            write_source(source, [source_row("test", 17, triples_independent())])
            events.learn(source, folder)
            write_source(source, [source_row("test", 18, triples_independent())])
            self.assertEqual(events.check(folder, source), 0)
            events.verify(folder)
            self.assertTrue((folder / "report.json").is_file())

    def test_concentrated_bias_and_pure_dependence_are_flagged(self):
        concentrated = [[0, 0, 0] for _ in range(SAMPLES)]
        dependent = [[i & 1, i & 1, i & 1] for i in range(SAMPLES)]
        for name, tokens in (("bias", concentrated), ("dependence", dependent)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                train = root / "train.jsonl"
                validation = root / "validation.jsonl"
                folder = root / "run"
                write_source(train, [source_row(name, 17, tokens)])
                write_source(validation, [source_row(name, 18, tokens)])
                events.learn(train, folder)
                self.assertEqual(events.check(folder, validation), 2)

    def test_validation_does_not_refit_the_frozen_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            folder = root / "run"
            write_source(train, [source_row("test", 17, triples_independent())])
            write_source(
                validation,
                [source_row("test", 18, [[0, 0, 0] for _ in range(SAMPLES)])],
            )
            events.learn(train, folder)
            self.assertEqual(events.check(folder, validation), 0)

    def test_training_seed_and_case_contract_are_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            changed = root / "changed.jsonl"
            folder = root / "run"
            row = source_row("test", 17, triples_independent())
            write_source(train, [row])
            events.learn(train, folder)
            with self.assertRaisesRegex(ValueError, "seed"):
                events.check(folder, train)
            write_source(
                changed, [source_row("test", 18, triples_independent(), ids=[0, 2])]
            )
            with self.assertRaises(ValueError):
                events.check(folder, changed)

    def test_support_is_not_statistical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, hold, run = root / "train", root / "hold", root / "run"
            write_source(
                train,
                [
                    source_row(
                        "mask", 32, triples_independent(), kind="logits", units=[0, 0]
                    )
                ],
            )
            rows = triples_independent()
            rows[5][1] = 3
            write_source(
                hold, [source_row("mask", 33, rows, kind="logits", units=[0, 0])]
            )
            events.learn(train, run)
            self.assertEqual(events.check(run, hold), 2)
            self.assertEqual(
                json.loads((run / "report.json").read_text())["support_violations"], 1
            )
            events.verify(run)

    def test_invalid_shapes_and_odd_sample_count_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, tokens in (
                ("odd", [[0, 1, 0] for _ in range(SAMPLES - 1)]),
                ("shape", [[0, 1]] + triples_independent()[1:]),
            ):
                with self.subTest(label=label):
                    source = root / f"{label}.jsonl"
                    write_source(source, [source_row(label, 17, tokens)])
                    with self.assertRaises(ValueError):
                        events.learn(source, root / label)

    def test_nonuniform_logits_and_arbitrary_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, hold, run = root / "train", root / "hold", root / "run"
            for seed, file in [(21, train), (25, hold)]:
                # All single-coordinate histograms are the same. Only the
                # pairing distinguishes this permutation from independence.
                pairs = [[i % 4, (i + 1) % 4] for i in range(SAMPLES)]
                write_source(
                    file,
                    [
                        source_row(
                            "shift",
                            seed,
                            pairs,
                            ids=list(range(4)),
                            units=[1 << 38] * 4,
                        ),
                        source_row(
                            "typed",
                            seed,
                            [[1]] * SAMPLES,
                            kind="logits",
                            units=[0, 1 << 149],
                        ),
                    ],
                )
            events.learn(train, run)
            self.assertEqual(events.check(run, hold), 2)
            report = json.loads((run / "report.json").read_text())["cases"]
            self.assertEqual(
                [r["alert"] for r in report["shift"]["checks"]], [False, False, True]
            )
            t = report["typed"]["checks"][0]["trial"]
            self.assertEqual([t["low"], t["high"]], [268941421, 268941422])
            events.verify(run)

    def test_verify_detects_selection_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "train.jsonl"
            folder = root / "run"
            write_source(source, [source_row("test", 17, triples_independent())])
            events.learn(source, folder)
            write_source(source, [source_row("test", 18, triples_independent())])
            events.check(folder, source)
            selection = folder / "selection.json"
            data = json.loads(selection.read_text())
            data["tampered"] = True
            selection.write_text(json.dumps(data) + "\n")
            with self.assertRaises(ValueError):
                events.verify(folder)


if __name__ == "__main__":
    unittest.main()
