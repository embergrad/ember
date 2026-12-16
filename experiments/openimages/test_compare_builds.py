"""CPU checks for alternating build controls."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from compare_full_builds import compare_builds

from compare_builds import profile, summarize


class BuildControls(unittest.TestCase):
    @patch("compare_full_builds.summarize")
    @patch("compare_full_builds.read")
    def test_full_controls(self, read, summarize_full):
        def event(path):
            return [
                dict(
                    extension_sha256=path.parent.name,
                    trainer_sha256="trainer",
                    mojo="1.2.0",
                )
            ]

        read.side_effect = event
        summarize_full.return_value = (
            {"mode": "graph", "ember": "0.4.6"},
            "test",
            "device",
            dict(gpu_samples=90, wall_s=92, warm_train_load_s=10),
        )
        runs = [(Path(k), Path(k)) for k in ("stock", "default", "pipeline")]
        report = compare_builds(*runs)
        self.assertNotIn("warm_train_load_s", report["pipeline"])
        self.assertEqual(
            [x.kwargs["pipeline"] for x in summarize_full.call_args_list],
            [False, False, True],
        )
        with self.assertRaisesRegex(ValueError, "separate extension"):
            compare_builds(runs[0], runs[1], runs[1])

        def modern(path):
            entry = event(path)[0]
            if path.parent.name == "pipeline":
                entry.update(
                    extension_sha256="default", upload_api="ember.data.BatchPipeline"
                )
            return [entry]

        read.side_effect = modern
        self.assertEqual(
            compare_builds(*runs)["pipeline"]["extension_sha256"], "default"
        )

    def test_hashes_are_evidence_not_a_float_gate(self):
        a, b = (
            dict(call_median_ms=10, final_sha256="hash1"),
            dict(call_median_ms=9, final_sha256="hash2"),
        )
        summary = summarize([dict(A=({}, a), B=({}, b)), dict(B=({}, b), A=({}, a))])[
            "results"
        ]
        self.assertFalse(summary["final_sha256"]["matched"])
        self.assertTrue(summary["final_sha256"]["repeatable_b"])
        self.assertAlmostEqual(summary["call_median_ms"]["paired_change_pct"][1], -10)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            summarize([dict(A=({"seed": 42}, {}), B=({"seed": 1}, {}))])

    def test_partial_or_traced(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            cfg = dict(
                backend="ember",
                mode="graph",
                extension="_ext.so",
                warmup=48,
                steps=1,
                batch_size=128,
                traced=False,
                warm_sha256="a",
                predictions_first32_sha256="b",
                final_sha256="c",
            )
            step = dict(step=49, loss=0.1, correct=120, load_ns=100, call_ns=900)
            (d / "steps.jsonl").write_text(json.dumps(step))
            (d / "config.json").write_text(json.dumps(cfg))
            self.assertEqual(profile(d)[1]["loaded_mean_ms"], 0.001)
            for bad in (
                dict(cfg, traced=True),
                dict(cfg, steps=2),
                dict(cfg, warmup=49),
            ):
                (d / "config.json").write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    profile(d)
