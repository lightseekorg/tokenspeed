"""End-to-end offline evidence, adaptive search, and strict replay tests."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_solver import ROOT, call

from tools import audit
from tools.problems import D, M, legal_row, validate
from tools.search import explore


def wrong_sampler(probs, coins):
    """A numerical fault fixture returning a masked token whenever possible."""
    return (probs == 0).int().argmax(1)


def config():
    return {
        "algorithm": {"name": "cdf"},
        "domain": {"sizes": [5, 19], "input": "fp32", "bits": 25},
        "budget": {"grid": 1},
        "kernel": {
            "device": "cpu",
            "adapter": "test_workflow:wrong_sampler",
            "interface": "sample",
        },
    }


OPTIONS = {"blind": True, "steps": 24, "shrink": 20, "seed": 17, "timeout_ms": 10000}


class Workflow(unittest.TestCase):
    def test_grid_coverage_and_failing_endpoint(self):
        files = ROOT / "examples/grid"
        with tempfile.TemporaryDirectory() as tmp:
            success = json.loads(
                call(
                    "cover",
                    files / "plan.json",
                    files / "weights.json",
                    Path(tmp) / "ok",
                )
            )
            bad = json.loads(
                call(
                    "cover",
                    files / "row-end.json",
                    files / "weights.json",
                    Path(tmp) / "miss",
                    code=2,
                )
            )
            self.assertEqual(
                (success["status"], success["coins"]), ("ALL_COINS", M - 1)
            )
            self.assertEqual(
                (bad["verdict"], bad["k"], bad["observed"]), ("NO_SUPPORT", M - 1, 4)
            )

    def test_only_domain_shapes_and_no_solver_data(self):
        cfg = config()

        def measure(q, i, phase, parent):
            self.assertNotIn("expected", q)
            self.assertTrue(legal_row(q["weights"], cfg["domain"]))
            return {"route": "control", "ids": [0], "mass": []}

        a = explore(cfg, [], OPTIONS, measure)
        b = explore(cfg, [], OPTIONS, measure)
        self.assertEqual(a, b)
        self.assertTrue(any(r["phase"] == "mutate" for r in a))
        self.assertTrue(all(r["phase"] != "solver" for r in a))

    def test_bad_domain_or_ignored_parameter_is_rejected(self):
        for name, value in (
            ("sizes", []),
            ("sizes", [0]),
            ("bits", True),
            ("input", "fp64"),
            ("representation", "logits"),
            ("ignored", 1),
        ):
            cfg = config()
            cfg["domain"][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate(cfg)

    def test_archive_rejects_changed_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s = f"q\tprob\t2\t2:{D // 2}\t1"
            (root / "input.tsv").write_text(s + "\n")
            (root / "observed.tsv").write_text(s + "2\t0\n")
            (root / "import.json").write_text('{"grid":1,"label":"example"}')
            with self.assertRaisesRegex(RuntimeError, "missing or altered question"):
                list(audit.load_archive(root))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is optional")
    def test_reassemble_and_certify_a_blind_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "evidence"
            audit.prepare(config(), root, OPTIONS)
            audit.execute(root)
            self.assertEqual(audit.finish(root), 2)
            summary = audit.load(root / "report.json")["groups"][0]
            self.assertGreater(summary["primary"]["NO_SUPPORT"], 0)
            self.assertTrue((root / "evidence-0-no_support" / "Witness.lean").exists())
            audit.verify(root)
            trace = root / "trace.jsonl"
            original = trace.read_text().splitlines()
            receipt = audit.load(root / "receipt.json")
            for key, value in (
                ("parent", 999),
                ("phase", "solver"),
                ("score", [0, 200]),
            ):
                lines = original.copy()
                rec = json.loads(lines[0])
                rec[key] = value
                lines[0] = json.dumps(rec)
                trace.write_text("\n".join(lines) + "\n")
                receipt["trace"] = audit.digest(trace)
                (root / "receipt.json").write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, "feedback history"):
                    list(audit.reassemble(root))
            with self.assertRaisesRegex(ValueError, "modified"):
                audit.verify(root)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is optional")
    def test_unindexed_gpu_reports_the_active_device(self):
        import torch

        from tools.adapters import Device

        cfg = config()
        cfg["kernel"] = {"device": "cuda", "adapter": "torch"}
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=1),
            patch.object(
                torch.cuda, "get_device_name", side_effect=lambda i: f"GPU {i}"
            ),
        ):
            worker = Device(cfg)
            self.assertEqual(worker.identity["card"], "GPU 1")
            self.assertEqual(str(worker.device), "cuda:1")


if __name__ == "__main__":
    unittest.main()
