"""CPU-only checks. Set OI_DETECTION_DATA=1 to verify the local cache too."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data import COUNTS, Dataset, ROOT, SOURCE, encode, read_boxes, sources, weights
from evaluate import decode, evaluate, metrics, nms


def oracle(y):
    p = np.clip(y, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class DetectionTests(unittest.TestCase):
    def test_roundtrip(self):
        gt = np.array(
            [[0, 0.05, 0.2, 0.3, 0.85], [1, 0.55, 0.3, 0.92, 0.6]], dtype=np.float32
        )
        y = encode([gt], 2)
        pred = decode(oracle(y), 0.1)
        np.testing.assert_allclose(
            pred[0][np.argsort(pred[0][:, 0]), 2:], gt[:, 1:], atol=1e-6
        )
        result = metrics(["a", "b"], [gt], pred)
        self.assertEqual(
            (result["map50"], result["recall"], result["precision"]), (1, 1, 1)
        )

    def test_collision_and_weights(self):
        gt = np.array([[0, 0.3, 0.3, 0.7, 0.7], [1, 0.4, 0.4, 0.6, 0.6]])
        y = encode([gt, gt[::-1]], 2)
        np.testing.assert_array_equal(y[0], y[1])
        self.assertEqual(y[:, 0].sum(), 2)
        self.assertEqual(y[:, 5].sum(), 2)
        np.testing.assert_allclose(
            weights(y).sum(axis=(2, 3)), [[2, 5, 5, 5, 5, 1, 1]] * 2, rtol=1e-6
        )
        result = metrics(["a", "b"], [gt], decode(oracle(y[:1]), 0.1))
        self.assertEqual(result["map50"], 0.5)
        self.assertEqual(result["recall"], 0.5)

    def test_nms_and_unique_matches(self):
        rows = np.array(
            [[0, 0.9, 0, 0, 1, 1], [0, 0.8, 0, 0, 1, 1], [1, 0.7, 0, 0, 1, 1]]
        )
        picked = nms(rows[::-1], 0.5)
        np.testing.assert_array_equal(picked, rows[[0, 2]])
        gt = np.array([[0, 0, 0, 1, 1]])
        score = metrics(["a"], [gt], [rows[:2]])
        self.assertEqual(score["true_positives"], 1)
        self.assertEqual(score["precision"], 0.5)
        self.assertEqual(score["map50"], 1)

    def test_threshold_does_not_change_ap(self):
        gt = np.array([[0, 0, 0, 1, 1]])
        rows = np.array([[0, 0.9, 0.4, 0.4, 0.5, 0.5], [0, 0.6, 0, 0, 0.5, 1]])
        for t, precision, recall in [
            (0, 0.5, 1),
            (0.6, 0.5, 1),
            (0.7, 0, 0),
            (1, 0, 0),
        ]:
            v = metrics(["a"], [gt], [rows], t)
            self.assertEqual(
                (v["map50"], v["precision"], v["recall"]), (0.5, precision, recall)
            )
        with self.assertRaises(ValueError):
            decode(np.full((1, 25, 8, 8), np.nan))

    def test_source_filter(self):
        image = "0123456789abcdef"
        row = f"{image},x,label,1,0,1,0,1,1,1,0,0,0"
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "boxes.csv"
            path.write_text(
                "\n".join(
                    [
                        "header",
                        row,
                        row,
                        row[:-5] + "1,0,0",
                        row.replace(",0,1,0,1,", ",0,0.001,0,1,"),
                    ]
                )
            )
            self.assertEqual(
                read_boxes(path, [image], {b"label": 0}), [[(0, 0, 0, 1, 1)]]
            )

    @unittest.skipUnless(os.getenv("OI_DETECTION_DATA") == "1", "requires OI-20 cache")
    def test_manifests(self):
        classes, ids = sources(SOURCE)
        # Pin every retained annotation independently of JPEG decoder versions.
        expected = {
            "train": "b5d111594562402330000d3fb8c503997ef213a95d5daa6c807703f65d676c56",
            "validation": "9da3d7b7a2dcc687eb4732ca41a76970ee7ecaa04d31107ee1e5e4c3efa8eee8",
            "test": "8653e98a9788c9f547e7da7758c7b85fa5b4423bca53f0efc2ed3e332671e35e",
        }
        for split, n in COUNTS.items():
            dataset = Dataset(split)
            meta = json.loads((ROOT / split / "manifest.json").read_bytes())
            del meta["images_sha256"]
            payload = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), expected[split])
            self.assertEqual(dataset.ids, ids[split])
            self.assertEqual(dataset.classes, classes)
            self.assertEqual(len(dataset), n)
            x, y, w = dataset.batch([2, 0])
            self.assertTrue(
                all(a.flags.c_contiguous and a.dtype == np.float32 for a in (x, y, w))
            )
            np.testing.assert_array_equal(w, dataset.weights[[2, 0]] / 2)
            result = evaluate(dataset, oracle(dataset.targets))
            self.assertEqual(result["precision"], 1)
            self.assertLessEqual(
                result["true_positives"], int(dataset.targets[:, 0].sum())
            )
            self.assertGreater(result["map50"], 0.85)
