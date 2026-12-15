"""Offline OI-20 data checks using synthetic samples only."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from loader import Dataset
from prepare import CLASSES, select


class DataTests(unittest.TestCase):
    def test_selection_reproducible_disjoint(self):
        groups = {name: {} for name in CLASSES}
        box = (1, 0, 0, 1, 1)
        groups[CLASSES[0]] = {b"a": box, b"b": box, b"c": box}
        groups[CLASSES[1]] = {b"a": box, b"d": box}
        seen = set()
        train = select(groups, "train", 2, seen)
        val = select(groups, "validation", 2, seen)
        self.assertEqual(len({r["image"] for r in train + val}), 4)
        for group in groups:
            groups[group] = dict(reversed(groups[group].items()))
        self.assertEqual(train, select(groups, "train", 2, set()))
        with self.assertRaises(ValueError):
            select(groups, "train", 5, set())

    def test_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot = root / "pilot"
            pilot.mkdir()
            rows = [
                dict(split="validation", image=str(i), label=i % 20) for i in range(500)
            ]
            (root / "validation.json").write_text(
                json.dumps(dict(classes=CLASSES, rows=rows))
            )
            pixels = np.zeros((500, 3, 64, 64), np.uint8)
            pixels[1, 2] = 255
            np.save(pilot / "validation_64.npy", pixels)
            labels = np.arange(500, dtype=np.int32) % 20
            np.save(pilot / "validation_labels.npy", labels)
            ds = Dataset(root, split="validation")
            x, y = ds.batch([1, 0])
            self.assertTrue(x.flags.c_contiguous)
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(x[0, 2, 0, 0], 1.0)
            np.testing.assert_array_equal(y, [1, 0])
            np.save(pilot / "validation_labels.npy", labels[::-1])
            with self.assertRaises(ValueError):
                Dataset(root, split="validation")
