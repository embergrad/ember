"""Verify upload order and lifetime boundaries without requiring CUDA."""

import contextlib
import io
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from loader import Dataset
from pipeline import Pipeline
from train import parse_args, run_split


class PipelineTests(unittest.TestCase):
    def test_synchronous_budget_rejects_overlap(self):
        from compare import read_run
        from time_budget import analyze

        with patch(
            "compare.read", return_value=[{"upload_protocol": "pinned-double-buffer"}]
        ):
            for report in (read_run, analyze):
                with self.assertRaisesRegex(ValueError, "Overlapped staging"):
                    report(Path("."))

    @unittest.skipUnless(os.environ.get("OI_UPLOAD") == "1", "requires upload build")
    def test_upload_guards(self):
        import ember
        from pipeline import pinned_inputs

        upload = ember._ext._oi20_upload
        x = ember.Tensor.zeros((2, 3, 64, 64), device="gpu")
        y = ember.Tensor.zeros((2,), device="gpu", dtype="int32")
        x.numpy()
        with pinned_inputs(2, 64) as (images, labels):
            a, b = images[0], labels[0]
            a.fill(0.25)
            b[:] = [5, 6]
            upload(x._t, y._t, a, b)
            np.testing.assert_array_equal(x.numpy(), a)
            np.testing.assert_array_equal(y.numpy(), b)
            for args in [
                (y._t, x._t, a, b),
                (x._t, y._t, a, b[:1]),
                (x._t, y._t, a, b.astype(np.int64)),
                (x._t, y._t, a[..., ::-1], b),
            ]:
                with self.assertRaisesRegex(Exception, "Expected|numpy_view|stride"):
                    upload(*args)

    def test_opt_in(self):
        self.assertFalse(parse_args([]).pipeline)
        self.assertTrue(parse_args(["--pipeline"]).pipeline)
        for extra in (
            "--mode eager",
            "--spark-lib test --trace-start 1 --trace-steps 1",
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(["--pipeline", *extra.split()])

    def test_order_and_tail(self):
        data = Dataset.__new__(Dataset)
        data.images = np.arange(11 * 3 * 4 * 4).astype(np.uint8).reshape(11, 3, 4, 4)
        data.labels = np.arange(11, dtype=np.int32)
        data.classes = list(map(str, range(20)))
        order = np.random.default_rng(42).permutation(11)
        events = []
        test = self

        class Fake:
            def __init__(self, slot):
                self.slot = slot
                self.x = self.y = SimpleNamespace(_t=self)

            def run(self):
                events.append(("run", self.slot))

            def read(self):
                events.append(("read", self.slot))
                return 1, self.labels

        def upload(slot, _, x, y):
            events.append(("upload", slot.slot))
            expected, _ = data.batch(y)
            test.assertTrue(np.array_equal(x, expected))
            slot.labels = y.copy()

        buffers = np.empty((2, 3, 3, 4, 4), np.float32), np.empty((2, 3), np.int32)
        pipeline = Pipeline(buffers, Fake(1), upload)
        batches = {3: Fake(0), 2: Fake(2)}
        result = run_split(data, order, batches, 3, pipeline=pipeline)
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["samples"], 11)
        self.assertEqual(
            events,
            [
                ("upload", 0),
                ("run", 0),
                ("upload", 1),
                ("read", 0),
                ("run", 1),
                ("upload", 0),
                ("read", 1),
                ("run", 0),
                ("upload", 2),
                ("read", 0),
                ("run", 2),
                ("read", 2),
            ],
        )

        def fail(slot, _, x, y):
            if slot.slot == 1:
                raise RuntimeError("staging failed")
            upload(slot, _, x, y)

        pipeline.upload = fail
        with self.assertRaisesRegex(RuntimeError, "staging failed"):
            run_split(data, order, batches, 3, pipeline=pipeline)
        self.assertEqual(events[-1], ("read", 0))
