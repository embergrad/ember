"""GPU inventory and coverage checks using saved data and small log fixtures."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import benchmark_suite as suite
import cli as benchmarks

REFERENCE = next(
    (Path(__file__).resolve().parents[2] / "docs/performance/results").glob(
        "2026-12-13-*-0.3.8-*/metadata.json"
    )
).parent


class CoverageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_inventory(self):
        cases = suite.inventory()
        self.assertEqual(suite.SUITE_VERSION, "1.2")
        self.assertEqual(
            {key: len(set(ids)) for key, ids in cases.items()},
            {"training": 84, "fused": 54, "kernels": 18, "tuning": 15},
        )
        for ids in cases.values():
            self.assertEqual(len(ids), len(set(ids)))

    def test_filters(self):
        cases = suite.training_cases(
            {
                "DATASETS": "mnist",
                "MODELS": "cnn",
                "PRECISIONS": "bf16",
                "BACKENDS": "torch ember",
                "MODES": "graph compile",
            }
        )
        self.assertEqual(
            [case[-2:] for case in cases],
            [("torch", "graph"), ("ember", "graph"), ("torch", "compile")],
        )
        with self.assertRaises(ValueError):
            suite.training_cases({"BACKENDS": "ember", "MODES": "compile"})
        with self.assertRaises(ValueError):
            suite.training_cases({"MODELS": "unknown"})

    def test_published_run_and_missing_epoch(self):
        self.assertEqual(
            set(benchmarks.training(REFERENCE, 3)), set(suite.inventory()["training"])
        )
        data = (REFERENCE / "epochs.jsonl").read_text().splitlines()
        (self.root / "epochs.jsonl").write_text("\n".join(data[1:]))
        meta = json.loads((REFERENCE / "metadata.json").read_text())
        path = self.root / "metadata.json"
        path.write_text(json.dumps(meta))
        capture = io.StringIO()
        with redirect_stdout(capture):
            self.assertFalse(benchmarks.verify(self.root, ["training"]))
        self.assertIn("83/84", capture.getvalue())
        self.assertIn("training.mnist-mlp-fp32-ember-eager", capture.getvalue())
        meta["suite_version"] = "2.0"
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "suite"):
            list(benchmarks.training(self.root, 3))

    def test_published_fused_csv(self):
        report = next(
            REFERENCE.parent.glob("2026-12-14-*-0.3.9-*/metadata.json")
        ).parent
        with redirect_stdout(io.StringIO()):
            self.assertTrue(benchmarks.verify(report, ["fused"]))
            self.assertFalse(benchmarks.verify(report, ["fused"], run="candidate"))
        for path in report.glob("fused-*.csv"):
            (self.root / path.name).write_bytes(path.read_bytes())
        path = self.root / "fused-ember.csv"
        path.write_text(path.read_text().replace("map_us", "map_ms"))
        self.assertFalse(
            any(
                key.startswith("fused.ember.")
                for key in benchmarks.fused(self.root, published=True)
            )
        )

    def test_tuning_coverage_follows_report_version(self):
        source = next(REFERENCE.parent.glob("*a100*/card.report.json"))
        report = json.loads(source.read_text())
        self.assertEqual(report["suite_version"], "1.0")
        self.assertEqual(len(suite.inventory("1.0")["tuning"]), 12)
        path = self.root / "card.report.json"
        with redirect_stdout(io.StringIO()):
            self.assertTrue(benchmarks.verify(source.parent, ["tuning"]))
            report["suite_version"] = suite.SUITE_VERSION
            path.write_text(json.dumps(report))
            self.assertFalse(benchmarks.verify(self.root, ["tuning"]))
            report["suite_version"] = "1.0"
            report["comparisons"] = [
                row for row in report["comparisons"] if row["group"] != "conv5_rows"
            ]
            path.write_text(json.dumps(report))
            self.assertFalse(benchmarks.verify(self.root, ["tuning"]))

    def test_fused_timings(self):
        for backend, device in (("ember", "gpu:0"), ("torch", "cuda")):
            lines = [
                f"| {label} | reads | {device} | {size} | 10 | 5 | 2 | 0 |"
                for _, label, size in suite.fused_cases(backend)
            ]
            (self.root / f"{backend}.log").write_text("\n".join(lines))
        self.assertEqual(
            set(benchmarks.fused(self.root)), set(suite.inventory()["fused"])
        )
        path = self.root / "torch.log"
        path.write_text(
            path.read_text().replace("cuda", "cpu", 1).replace(" | 2 |", " | |")
        )
        remaining = set(benchmarks.fused(self.root))
        self.assertIn("fused.torch.gelu-grad.65536", remaining)
        self.assertNotIn("fused.torch.gelu.65536", remaining)
        self.assertNotIn("fused.torch.silu.65536", remaining)

    def test_kernels_and_tuning(self):
        path = self.root / "comparison.json"
        rows = [
            {"shape": case, "before": 1, "after": 1, "samples": [[1], [1]]}
            for case in suite.CASES
        ]
        path.write_text(json.dumps({"comparisons": rows}))
        self.assertEqual(
            set(benchmarks.kernel_cases(path)), set(suite.inventory()["kernels"])
        )
        rows[0]["samples"] = [[], []]
        path.write_text(json.dumps({"comparisons": rows}))
        self.assertEqual(len(list(benchmarks.kernel_cases(path))), 17)
        for version in ("1.1", "1.2"):
            groups = [
                {"group": group, "shape": shape, "unit": "us", "samples": [[1], [1]]}
                for group, shapes in suite.tuning_groups(version).items()
                for shape in shapes[:-1]
            ]
            report = {"comparisons": groups, "suite_version": version}
            for quick, count in [(True, 0), (False, 15)]:
                path.write_text(json.dumps(dict(report, quick=quick)))
                self.assertEqual(len(list(benchmarks.kernel_cases(path, True))), count)
            if version == "1.1":
                # The same rows cannot establish 1.2 family coverage.
                report.update(suite_version="1.2", quick=False)
                path.write_text(json.dumps(report))
                self.assertEqual(len(list(benchmarks.kernel_cases(path, True))), 12)
