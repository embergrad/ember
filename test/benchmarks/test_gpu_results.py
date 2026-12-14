"""Exercise report generation with synthetic records, without a GPU."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import summarize_gpu_training as results


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.root = self.folder / "reports"
        self.meta = {
            "base_version": "0.3.7",
            "build": {
                "kind": "development",
                "source_commit": "a" * 40,
                "profile": "general",
            },
            "gpu_tests": {"passed": 29},
            "started_utc": "2026-12-13T21:00:00+00:00",
            "gpu": "Test GPU",
            "ember": "0.3.7",
            "torch": "2.15.0+cu132",
            "cuda": "13.2",
            "driver": "test",
            "cudnn": 92600,
            "sm": "12.0",
            "sms": 36,
            "python": "3.12",
            "numpy": "2.5",
            "mojo": "1.2",
        }
        (self.folder / "metadata.json").write_text(json.dumps(self.meta))
        for dataset, model in results.MODELS:
            for precision in ("fp32", "tf32", "bf16"):
                for backend, modes in results.MODES.items():
                    for mode in modes:
                        self.write_case(dataset, model, precision, backend, mode)

    def write_case(self, dataset, model, precision, backend, mode):
        name = f"{dataset}-{model}-{precision}-{backend}-{mode}"
        (self.folder / f"{name}.memory.csv").write_text("now,0,123\n")
        compiled = mode in results.COMPILE_MODES
        with (self.folder / f"{name}.jsonl").open("w") as file:
            for epoch in range(1, 4):
                batch = results.MODELS[dataset, model][1]
                steps = 60000 // batch
                rate = 1000 if mode == "graph" or epoch == 1 else 100 * epoch
                row = {
                    "dataset": dataset,
                    "model": model,
                    "precision": precision,
                    "backend": backend,
                    "mode": mode,
                    "version": self.meta[backend],
                    "batch": batch,
                    "steps": steps,
                    "epoch": epoch,
                    "epochs": 3,
                    "smoke": False,
                    "compile_mode": results.COMPILE_MODES.get(mode),
                    "compile_events": min(epoch, 2) if compiled else 0,
                    "compile_seconds": 1 if compiled else None,
                    "first_step_seconds": 1,
                    "setup_seconds": 1,
                    "seconds": steps * batch / rate,
                    "loss": 1,
                    "accuracy_pct": 96 if mode == "graph" else 98,
                    "images_per_second": rate,
                    "ms_per_step": 1000 * batch / rate,
                }
                print(json.dumps(row), file=file)

    def publish(self, *extra):
        argv = [
            "summary",
            str(self.folder),
            "--publish",
            str(self.root),
            "--build",
            "Test",
        ]
        with (
            patch.object(
                results.gpu_submission, "validate", return_value="development"
            ),
            patch.object(sys, "argv", argv + list(extra)),
            redirect_stdout(io.StringIO()),
        ):
            results.main()

    def test_inflated_rate(self):
        path = self.folder / "mnist-mlp-fp32-ember-eager.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        rows[1]["images_per_second"] *= 2
        path.write_text("\n".join(map(json.dumps, rows)))
        with self.assertRaisesRegex(ValueError, "inconsistent timing"):
            self.publish()

    def test_explicit_failure_excludes_entire_workload(self):
        case = "mnist-mlp-fp32-ember-graph"
        failures = self.folder / "failures.json"
        failures.write_text(json.dumps({case: "Timed out"}))
        with self.assertRaisesRegex(ValueError, "cannot exclude a full run"):
            self.publish("--failures", str(failures))
        (self.folder / f"{case}.jsonl").write_text("")
        self.publish("--failures", str(failures))
        (report,) = self.root.iterdir()
        self.assertIn("Timed out", (report / "index.md").read_text())
        self.assertNotIn("mnist-mlp-fp32", (report / "comparisons.csv").read_text())
        self.assertIn("mnist-mlp-fp32", (report / "summary.csv").read_text())

    def test_report(self):
        self.publish()
        (report,) = self.root.iterdir()
        self.assertIn("PyTorch 2.15.0+cu132", (report / "index.md").read_text())
        self.assertEqual(len((report / "epochs.jsonl").read_text().splitlines()), 252)
        with (report / "comparisons.csv").open() as file:
            pairs = list(csv.DictReader(file))
        self.assertEqual(len(pairs), 12)
        for pair in pairs:
            self.assertEqual(pair["best_ember"], "eager")
            self.assertEqual(pair["best_torch"], "compile")
            self.assertAlmostEqual(float(pair["ember_vs_best_torch"]), 250 / 300)
        with self.assertRaises(FileExistsError):
            self.publish()

    def test_mixed_versions(self):
        self.meta["torch"] = "2.15.1"
        self.write_case("mnist", "mlp", "fp32", "torch", "graph")
        with self.assertRaisesRegex(ValueError, "inconsistent torch builds"):
            self.publish()
        self.assertFalse(self.root.exists())

    def test_incomplete(self):
        (self.folder / "mnist-mlp-fp32-ember-eager.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "complete epochs"):
            self.publish()
        self.assertFalse(self.root.exists())
