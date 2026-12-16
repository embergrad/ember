"""Verify the operating-point comparisons independently of training."""

import unittest

import numpy as np

from quality_diagnostics import diagnostics


class QualityDiagnostics(unittest.TestCase):
    def test_sizes_and_operating_points(self):
        boxes = [np.array([[0, 0, 0, 1, 1], [0, 0.1, 0.1, 0.2, 0.2]])]
        rows = [
            np.array(
                [
                    [0, 0.95, 0, 0, 1, 1],
                    [0, 0.91, 0, 0, 1, 1],
                    [0, 0.81, 0.1, 0.1, 0.2, 0.2],
                    [0, 0.42, 0.2, 0.2, 0.4, 0.4],
                ]
            )
        ]
        result = diagnostics(["item"], boxes, rows)
        self.assertAlmostEqual(result["map50"], (1 + 2 / 3) / 2)
        # Ignore the large match but keep its duplicate as a false positive.
        self.assertEqual(result["small_map50"], 0.5)
        self.assertEqual(result["at_recall15"]["fp"], 0)
        self.assertEqual(result["at_one_fp"]["small_recall"], 1)
        self.assertEqual(result["f1"]["threshold"], 0.81)
        held = diagnostics(["item"], boxes, rows, cutoff=0.92)
        self.assertNotIn("f1", held)
        self.assertEqual(held["fixed"]["threshold"], 0.92)
        self.assertEqual(held["fixed"]["small_recall"], 0)
        self.assertEqual(held["fixed"]["tp"], 1)

    def test_do_not_split_score_ties(self):
        boxes = [np.array([[0, 0.1, 0.1, 0.2, 0.2]])]
        rows = [np.array([[0, 0.8, 0.1, 0.1, 0.2, 0.2]] * 3)]
        result = diagnostics(["item"], boxes, rows)
        self.assertEqual(result["at_recall15"]["fp"], 2)
        self.assertEqual(result["at_one_fp"]["tp"], 0)
        self.assertIsNone(result["at_one_fp"]["threshold"])
        empty = diagnostics(["item"], boxes, [np.empty((0, 6))])
        self.assertIsNone(empty["at_recall15"])
        self.assertEqual(empty["small_map50"], 0)
        self.assertEqual(empty["f1"]["threshold"], 1)
