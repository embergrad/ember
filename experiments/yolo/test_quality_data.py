"""CPU-only grid and scoring tests plus optional cache verification."""

import os
import unittest
from unittest.mock import patch

import numpy as np

import data
import evaluate
import quality_data as q
import quality_evaluate as qe


def fixture(multi=False, augment=False, assignment=False):
    boxes = [
        [[0, 0.375, 0.375, 0.625, 0.625], [1, 0.45, 0.45, 0.55, 0.55]],
        [[2, 0.125, 0.25, 0.25, 0.375]],
        [[3, 0.05, 0.1, 0.25, 0.5], [3, 0.45, 0.6, 0.75, 0.9]],
    ]
    ds = q.Dataset.__new__(q.Dataset)
    ds.ids = ["a", "b", "c"]
    ds.classes = list(range(20))
    ds.boxes = [np.asarray(b, dtype=np.float32) for b in boxes]
    ds.images = np.arange(3 * 3 * 128 * 128, dtype=np.uint8).reshape(3, 3, 128, 128)
    ds.seed = 42
    ds._epoch = None
    ds.augment = augment
    ds.geometric = False
    ds._annotations = boxes
    ds.size = 128
    ds.multiscale = multi
    ds.assignment = assignment
    ds.shape = q.layout(128, multi)
    ds._targets = [
        q.sparse(boxes, 128, multi, flip, assignment)
        for flip in range(2 if augment else 1)
    ]
    return ds


class QualityData(unittest.TestCase):
    def test_geometry(self):
        image = np.arange(3 * 16 * 16, dtype=np.uint8).reshape(3, 16, 16)
        boxes = [[0, 0.25, 0.25, 0.75, 0.75], [1, 0, 0, 0.1, 0.1]]
        crop, labels = q.transform(image, boxes, True, (12, 1, -1))
        # left=3, top=1 in mirrored coordinates, scale 16/12.
        self.assertEqual(len(labels), 1)
        np.testing.assert_allclose(labels[0], [0, 1 / 12, 3 / 12, 9 / 12, 11 / 12])
        self.assertEqual(crop[0, 0, 0], image[0, 1, 12])
        self.assertEqual(crop[0, -1, -1], image[0, 12, 1])
        shifted, _ = q.transform(image, boxes, False, (16, -1, 1))
        self.assertTrue((shifted[:, :, 0] == 114).all())
        self.assertTrue((shifted[:, -1] == 114).all())
        unchanged, original = q.transform(image, boxes[1:], False, (12, 1, -1))
        np.testing.assert_array_equal(unchanged, image)
        self.assertEqual(original, boxes[1:])
        ds = fixture(True, True, True)
        ds.geometric = True
        a = ds.batch([0, 1, 2], epoch=2)
        b = ds.batch([2, 0, 1], epoch=2)
        for left, right in zip(a, b, strict=True):
            np.testing.assert_array_equal(left[[2, 0, 1]], right)
        np.testing.assert_allclose(a[2][:, 0].sum(axis=(1, 2)), 2 / 3, atol=1e-6)

    def test_high_resolution_nms(self):
        rng = np.random.default_rng(42)
        for size in q.HIGH_SIZES:
            z = rng.standard_normal((1, *q.layout(size, True)), dtype=np.float32)
            # One heavily populated class spans multiple NMS blocks.
            z[:, 5, :, :700] = 15
            with patch.dict(os.environ, OI_NMS_LIB=""):
                expected = qe.decode(z)
            np.testing.assert_array_equal(expected[0], qe.decode(z)[0])
            self.assertEqual(z.shape[-1], 5 * (size // 16) ** 2)

    def test_assignment(self):
        boxes = [[[0, 0.4, 0.4, 0.5, 0.5], [1, 0.41, 0.41, 0.49, 0.49]]]
        with self.assertRaises(ValueError):
            q.sparse(boxes, 128, False, False, True)
        for flipped in (False, True):
            rows, _ = q.sparse(boxes, 128, True, flipped, True)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1, 0], rows[0, 6])
            self.assertEqual(rows[1, 6], rows[0, 0])
            self.assertAlmostEqual(rows[1, 2], 0.4 if flipped else 0.6)
            # A large box owns its primary cell before small-box rescue.
            reserved = [boxes[0] + [[2, 0.2, 0.2, 0.7, 0.7]]]
            rows, _ = q.sparse(reserved, 128, True, flipped, True)
            self.assertEqual(set(rows[:, 1]), {0, 2})
        ds = fixture(multi=True, assignment=True)
        _, y, w = ds.batch([0, 1])
        # Both centers occupied on the first frame; neither may be penalized.
        np.testing.assert_array_equal(w[0, 0][y[0, 0] == 1], [0.25, 0.25])
        np.testing.assert_allclose(w[:, 0].sum(axis=(1, 2)), 1, atol=1e-6)
        self.assertEqual(w[1, 0, 0, 256 + 2 * 8 + 1], 4 * w[1, 0, 0, 0])

    def test_scatter_and_augmentation(self):
        ds = fixture(augment=True)
        _, target, w = ds.batch([0, 1, 2])
        self.assertEqual(target[:, 0].sum(), 4)
        np.testing.assert_array_equal(w, data.weights(target) / 3)
        idx = [2, 1, 0]
        x, y, w = ds.batch(idx, epoch=4)
        expected = ds.batch([0, 1, 2], epoch=4)
        for actual, ref in zip((x, y, w), expected, strict=True):
            np.testing.assert_array_equal(actual, ref[idx])
        self.assertFalse(np.array_equal(x, ds.batch(idx)[0]))
        self.assertTrue(np.all((x >= 0) & (x <= 1)))
        # Test exact center on a grid boundary and left/right transform.
        ds._random[:] = [0, 0.5]
        x, y, w = ds.batch([0, 1], epoch=4)
        np.testing.assert_allclose(x, ds.images[:2, :, :, ::-1] / 255, atol=1e-7)
        self.assertEqual(y[0, 0, 4, 4], 1)
        self.assertEqual(y[1, 0, 2, 6], 1)
        self.assertAlmostEqual(y[1, 1, 2, 6], 0.5)
        np.testing.assert_array_equal(w, data.weights(y) / 2)
        with self.assertRaises(ValueError):
            ds.batch([-1])

    def test_both_heads(self):
        ds = fixture(multi=True)
        _, y, w = ds.batch([0, 1, 2])
        self.assertEqual(y.shape, (3, 25, 1, 320))
        self.assertEqual(y[:, 0, :, :256].sum(), 2)
        self.assertEqual(y[:, 0, :, 256:].sum(), 3)
        np.testing.assert_allclose(w[:, 0].sum(axis=(1, 2)), 2 / 3, atol=1e-6)
        np.testing.assert_allclose(w[:, 1:5].sum(axis=(2, 3)), 5 / 3, atol=1e-6)
        p = np.clip(y, 1e-6, 1 - 1e-6)
        score = qe.evaluate(ds, np.log(p / (1 - p)))
        self.assertEqual(score["map50"], 1)
        self.assertEqual(score["true_positives"], 5)
        self.assertEqual(q.layout(160, True), (25, 1, 500))

    def test_suppression_and_full_ranking(self):
        rows = np.array(
            [
                [0, 0.8, 0, 0, 1, 1],
                [0, 0.8, 0.01, 0, 1, 1],
                [1, 0.7, 0, 0, 1, 1],
                [2, 0.001, 0, 0, 1, 1],
            ],
            np.float32,
        )
        np.testing.assert_array_equal(qe.nms(rows, 0.5), rows[[0, 2, 3]])
        z = np.random.default_rng(42).standard_normal((12, 25, 8, 8), dtype=np.float32)
        for old, new in zip(evaluate.decode(z), qe.decode(z), strict=True):
            np.testing.assert_array_equal(old, new)
        with self.assertRaises(ValueError):
            qe.decode(z[:, :, :, :6])

    @unittest.skipUnless(
        os.getenv("OI_DETECTION_DATA") == "1", "requires full image cache"
    )
    def test_prefix_and_cache(self):
        names, splits = q.image_ids(data.SOURCE)
        for split, n in data.COUNTS.items():
            ref = data.Dataset(split)
            ds = q.Dataset(split, count=n)
            self.assertEqual(ds.ids, splits[split][:n])
            self.assertEqual(names, ds.classes)
            self.assertEqual(ds.ids, ref.ids)
            np.testing.assert_array_equal(ds.images, ref.images)
            for i in range(0, n, 128):
                ids = np.arange(i, i + 128)
                for a, b in zip(ds.batch(ids), ref.batch(ids), strict=True):
                    np.testing.assert_array_equal(a, b)
        expanded = q.Dataset("train", size=160, multiscale=True, augment=True)
        self.assertEqual(len(expanded), 50000)
        x, y, w = expanded.batch(np.arange(49984, 50000), epoch=2)
        self.assertEqual(x.shape, (16, 3, 160, 160))
        self.assertEqual(y.shape, w.shape)
        np.testing.assert_allclose(w[:, 0].sum(axis=(1, 2)), 2 / 16, atol=1e-6)
