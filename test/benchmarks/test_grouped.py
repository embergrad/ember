"""Check grouping, feedback and parity gates without a GPU or either framework."""

import unittest
from unittest.mock import patch

import numpy as np

import grouped


class GroupedTraining(unittest.TestCase):
    def setUp(self):
        self.images = np.arange(12, dtype=np.uint8).reshape(12, 1)
        self.labels = np.arange(12, dtype=np.int32)
        self.order = np.array([[7, 8], [4, 0], [1, 5], [2, 6], [9, 3]])

    def epoch(self, train, size=2):
        return grouped.train_epoch(
            train,
            self.images,
            self.labels,
            self.order,
            size,
            np.float32(2),
            np.float32(-1),
        )

    def test_staging_and_order(self):
        counts = []

        def train(x, y):
            counts.append(len(x))
            np.testing.assert_array_equal(x[:, :, 0], 2 * y - 1)
            return x[:, 0, 0].copy()

        metrics = self.epoch(train)
        self.assertEqual(counts, [2, 2, 1])
        self.assertEqual(metrics["updates"], 5)
        self.assertEqual(metrics["loss_reads"], 3)
        self.assertEqual(metrics["samples"], 10)
        expected = np.array([13, 7, 1, 3, 17], np.float32)
        self.assertEqual(metrics["losses_sha256"], grouped.digest(expected))
        self.assertEqual(
            metrics["losses_sha256"], self.epoch(train, 1)["losses_sha256"]
        )

    def test_failure_no_retry_and_explicit_restart(self):
        calls = []

        def train(x, y):
            calls.append(y[0, 0])
            if len(calls) == 2:
                raise RuntimeError("partial group")
            return np.ones(len(y), np.float32)

        with self.assertRaisesRegex(RuntimeError, "partial group"):
            self.epoch(train)
        self.assertEqual(calls, [7, 1])
        self.assertEqual(self.epoch(train)["updates"], 5)
        self.assertEqual(calls[2:], [7, 1, 9])

    def test_reject_lost_or_invalid_losses(self):
        for result in (
            np.ones(1, np.float32),
            np.ones(2),
            np.full(2, np.nan, np.float32),
        ):
            with self.assertRaises(ValueError):
                self.epoch(lambda x, y: result[: len(x)])

    def test_compare_checks_each_epoch_and_state_before_timing(self):
        def records(size):
            return [
                dict(
                    kind="run",
                    dataset=dict(split_counts=dict(train=35)),
                    config=dict(
                        group_size=size, batch_size=2, staging_bytes=size, epochs=1
                    ),
                    seed=42,
                    repos={},
                    hardware={},
                    framework="ember",
                ),
                dict(kind="initial", weights_sha256="w0", optimizer_sha256="s0"),
                dict(
                    kind="metric",
                    split="train",
                    epoch=1,
                    elapsed_s=1 / size,
                    updates=17,
                    loss_reads=17 if size == 1 else 2,
                    order_sha256="rows",
                    losses_sha256="loss",
                ),
                dict(kind="metric", split="test", epoch=1, predictions_sha256="preds"),
                dict(kind="final", weights_sha256="w1", optimizer_sha256="s1"),
                dict(kind="end", status="completed"),
            ]

        def compare(candidate):
            with patch.object(
                grouped.spark, "read_events", side_effect=[records(1), candidate]
            ):
                return grouped.compare("a", "b")

        self.assertEqual(compare(records(16)), (1, 1 / 16))
        for index, field in [
            (0, "seed"),
            (1, "weights_sha256"),
            (2, "loss_reads"),
            (2, "updates"),
            (2, "losses_sha256"),
            (2, "order_sha256"),
            (3, "predictions_sha256"),
            (4, "weights_sha256"),
            (4, "optimizer_sha256"),
            (5, "status"),
        ]:
            candidate = records(16)
            candidate[index][field] = "changed"
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare(candidate)
