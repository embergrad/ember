"""CPU-only checks of seed matching and exact training parity."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import seed_parity as parity


class SeedParity(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        shapes = patch.object(parity, "SHAPES", ((1,),))
        shapes.start()
        self.addCleanup(shapes.stop)

    def fixture(self, build, seed=42, value=0.0, difference=None):
        config = dict(
            seed=seed,
            lr=0.01,
            classes=["a", "b"],
            manifest_sha256="a" * 64,
            validation_sha256="b" * 64,
        )
        for split in ("train", "test"):
            directory = self.root / f"oi20-rgb-{build}-{split}-sample"
            directory.mkdir(exist_ok=True)
            rows = [
                dict(
                    kind="run",
                    config=config,
                    timestamp="unused",
                    run_id=directory.name,
                    extension_sha256="c" * 64,
                    trainer_sha256="d" * 64,
                    mojo="1.2.0",
                )
            ]
            for name in ("train", "val") if split == "train" else ("test",):
                rows.append(
                    dict(
                        kind="metric",
                        epoch=1,
                        split=name,
                        loss=1.0,
                        accuracy=0.5,
                        class_accuracy={"a": 0.5, "b": 0.5},
                        confusion=[[1, 1], [1, 1]],
                        manifest_sha256="e" * 64,
                    )
                )
                if name == difference:
                    # Preserve every accuracy while changing the class supports.
                    rows[-1]["confusion"] = [[2, 2], [1, 1]]
            rows.append(dict(kind="end", timestamp="unused"))
            (directory / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
            if split == "train":
                metadata = dict(
                    schema=1,
                    config=config,
                    epoch=parity.EPOCHS,
                    step=parity.EPOCHS * parity.STEPS,
                )
                np.savez(
                    directory / "last.npz",
                    metadata=json.dumps(metadata),
                    p0=np.array([value], dtype=np.float32),
                )

    @patch.object(parity, "device", return_value=("gpu", 1))
    @patch.object(parity, "compare_builds", return_value={})
    def test_exact_parity(self, *_):
        # compare_builds independently validates the real 25-epoch schedule.
        self.fixture("stock", value=1)
        self.fixture("default")
        self.fixture("pipeline")
        parity.group(self.root, 42, "sample")
        with self.assertRaisesRegex(ValueError, "Wrong seed"):
            parity.group(self.root, 43, "sample")
        self.fixture("pipeline", value=-0.0)
        with self.assertRaisesRegex(ValueError, "checkpoint bytes"):
            parity.group(self.root, 42, "sample")
        self.fixture("pipeline", value=np.nan)
        with self.assertRaisesRegex(ValueError, "Invalid parameter"):
            parity.group(self.root, 42, "sample")
        for split in ("train", "val", "test"):
            self.fixture("pipeline", difference=split)
            with self.assertRaisesRegex(ValueError, f"{split} metrics differ"):
                parity.group(self.root, 42, "sample")

    def test_missing_and_duplicate(self):
        with self.assertRaises(FileNotFoundError):
            parity.group(self.root, 42, "missing")
        with patch.object(parity, "group", return_value=("same", {})):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parity.compare_seeds(self.root, [(42, "a"), (42, "b")])
        with patch.object(parity, "group", side_effect=[("gpu1", {}), ("gpu2", {})]):
            with self.assertRaisesRegex(ValueError, "changed"):
                parity.compare_seeds(self.root, [(42, "a"), (43, "b")])

    def test_paired_differences(self):
        baseline = dict(
            wall_s=10,
            warm_train_s=7,
            warm_val_s=1,
            final_val=0.5,
            test=0.51,
            test_loss=2.5,
        )
        summary = {}
        for seed, wall, test in [(42, 8, 0.506), (43, 9, 0.512)]:
            candidate = dict(baseline, wall_s=wall, test=test)
            summary[seed] = dict(stock=baseline, default=candidate, pipeline=candidate)
        log = io.StringIO()
        with redirect_stdout(log):
            parity.report(summary)
        self.assertIn("| 42 | default | 8.000 | -2.000 |", log.getvalue())
        self.assertIn(
            "| Mean | pipeline | 8.500 | -1.500 | 7.000 | 1.000 | 50.00 | 50.90 | -0.10 |",
            log.getvalue(),
        )
