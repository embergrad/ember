"""Accounting tests with synthetic clocks. No datasets or GPU needed."""

import unittest
from unittest.mock import patch

from compare import EPOCHS, MATCH, STEPS
from time_budget import budget, compare_runs, components


class TimeBudgetTests(unittest.TestCase):
    def setUp(self):
        self.steady = components(
            dict(elapsed_s=6, load_s=1),
            dict(elapsed_s=2, load_s=0.25),
            dict(elapsed_s=0.5),
        )
        self.wall = EPOCHS * 8.5 + 2 + 0.125

    def test_signed_first_epoch_and_nested_clocks(self):
        epochs = [self.steady] * EPOCHS
        epochs[0] = dict(self.steady, train_other=8, val_load=0.125)
        result = budget(2, self.wall + 2.875, epochs, first_call=2)
        terms = result["terms_s"]
        self.assertEqual(terms["train_other"], EPOCHS * 5)
        self.assertEqual(terms["val_other"], EPOCHS * 1.75)
        self.assertEqual(terms["first_excess"], 2.875)
        self.assertEqual(terms["remainder"], 0.125)
        self.assertAlmostEqual(result["first_call_minus_warm_step_s"], 2 - 5 / STEPS)
        self.assertEqual(sum(terms.values()), result["wall_s"])

    def test_invalid_clocks(self):
        with self.assertRaises(ValueError):
            budget(2, self.wall - 1, [self.steady] * EPOCHS)
        with self.assertRaises(ValueError):
            budget(2, self.wall, [self.steady] * EPOCHS, first_call=6)

    @patch("time_budget.analyze")
    def test_negative_component_and_different_device(self, analyze):
        common = dict.fromkeys(MATCH, 0)
        left = dict(common, ember="v1", mode="graph")
        right = dict(
            common, framework="pytorch", source_ember="v1", mode="reduce-overhead"
        )
        a = budget(2, self.wall, [self.steady] * EPOCHS)
        b = budget(1, self.wall - 1, [self.steady] * EPOCHS)
        analyze.side_effect = [(left, "gpu", a), (right, "gpu", b)]
        result = compare_runs("a", "b")
        self.assertEqual(result["wall_delta_s"], -1)
        self.assertEqual(result["delta_s"]["startup"], -1)
        analyze.side_effect = [(left, "gpu", a), (right, "other", b)]
        with self.assertRaisesRegex(ValueError, "Different GPUs"):
            compare_runs("a", "b")
