"""Small CPU contracts and opt-in OI-Small GPU checks."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from train import (
    ROOT,
    batch_lr,
    compiler_metadata,
    estimate,
    order_for_epoch,
    parse_args,
    restore,
    save_checkpoint,
)


class Contracts(unittest.TestCase):
    def test_selected_compiler_record(self):
        selected = Mock(version="1.2.0+ember.5", generic=True)
        with patch("train.version", return_value="1.2.0"):
            self.assertEqual(compiler_metadata(object()), {"mojo": "1.2.0"})
            self.assertEqual(
                compiler_metadata(Mock(_selection=selected)),
                {"mojo": "1.2.0+ember.5", "map_backend": "generic"},
            )
        selected.check_driver.assert_called_once()

    def test_pilot_guards(self):
        opts = parse_args([])
        self.assertEqual(
            (opts.full, opts.epochs, opts.size, opts.batch_size), (False, 1, 64, 128)
        )
        for flags in (
            "--full",
            "--confirm-full",
            "--full --confirm-full --limit 4",
            "--evaluate-test x",
            "--estimate-full",
            "--trace-steps 2",
            "--spark-lib x --trace-start 1 --trace-steps 33",
        ):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(flags.split())

    def test_epoch_order(self):
        a = order_for_epoch(137, 42, 2)
        np.testing.assert_array_equal(np.sort(a), np.arange(137))
        np.testing.assert_array_equal(a, order_for_epoch(137, 42, 2))
        self.assertFalse(np.array_equal(a, order_for_epoch(137, 42, 1)))

    def test_partial_batch_keeps_per_example_weight(self):
        # 5,000 and 50,000 leave 8 and 80 examples at batch size 128.
        for count in (128, 8, 80, 1):
            self.assertAlmostEqual(batch_lr(0.01, count, 128) / count, 0.01 / 128)

    def test_projection(self):
        result = estimate(10, [(9, 2, 1), (3, 2, 1), (5, 2, 1)])
        self.assertEqual(result["full_s"], 10 + 5 + 25 * (40 + 20 + 1))
        self.assertEqual(result["full_range_s"], [15 + 25 * 51, 15 + 25 * 71])
        self.assertEqual(result["full_with_optional_test_s"], result["full_s"] + 20)

    def test_invalid_checkpoint_leaves_model_unchanged(self):
        config = dict(batch_size=4, train_samples=5, manifest_sha256="original")
        model = Mock()
        model.state_dict.return_value = {"p0": np.ones((3, 2), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.npz"
            save_checkpoint(path, model, config, epoch=1, step=2)
            changed = dict(config, manifest_sha256="different")
            with self.assertRaisesRegex(ValueError, "dataset mismatch"):
                restore(path, model, changed)
            save_checkpoint(path, model, config, epoch=1, step=1)
            with self.assertRaisesRegex(ValueError, "epoch boundary"):
                restore(path, model, config)
            model.load_state_dict.assert_not_called()


@unittest.skipUnless(
    os.environ.get("OI_SMOKE") == "1", "requires pilot data and Ember GPU wheel"
)
class Training(unittest.TestCase):
    def test_epoch_boundary(self):
        # Fresh processes catch hidden dependence on the previous tape or RNG.
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            root = Path(folder)

            def run(name, epochs, *extra):
                out = root / name
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("train.py")),
                        "--batch-size",
                        "4",
                        "--limit",
                        "5",
                        "--epochs",
                        str(epochs),
                        "--run-dir",
                        str(out),
                        *extra,
                    ],
                    check=True,
                )
                return out / "last.npz"

            direct = run("direct", 2)
            eager = run("eager", 2, "--mode", "eager")
            first = run("first", 1)
            resumed = run("resumed", 2, "--resume", str(first))
            with (
                np.load(direct) as a,
                np.load(resumed) as b,
                np.load(eager) as e,
                np.load(first) as f,
            ):
                self.assertEqual(set(a.files), set(b.files))
                self.assertEqual(json.loads(b["metadata"].item())["step"], 4)
                changed = False
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
                    if key != "metadata":
                        np.testing.assert_array_equal(a[key], e[key])
                        changed |= not np.array_equal(a[key], f[key])
                self.assertTrue(changed)
            records = [
                json.loads(line)
                for line in (root / "resumed" / "metrics.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(
                [r["kind"] for r in records],
                ["run", "metric", "metric", "checkpoint", "end"],
            )
            self.assertEqual([records[0]["step"], records[-1]["step"]], [2, 4])
            self.assertEqual(int(np.sum(records[1]["confusion"])), 5)
            self.assertEqual(len(records[1]["class_accuracy"]), 20)


if __name__ == "__main__":
    unittest.main()
