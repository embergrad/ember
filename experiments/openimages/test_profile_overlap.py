"""Synthetic CUPTI records exercise attribution without a GPU."""

import unittest
from unittest.mock import patch

import profile_overlap as probe


def row(start, end, stream, **fields):
    return dict(start_ns=start, end_ns=end, stream=stream, **fields)


@patch.object(probe, "STEPS", 2)
class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.copies = [
            row(0, 5, 2, direction="H2D", bytes=probe.IMAGE, src_kind=2),
            row(10, 20, 2, direction="H2D", bytes=probe.IMAGE, src_kind=2),
            row(20, 21, 2, direction="H2D", bytes=512, src_kind=2),
            row(25, 30, 1, direction="D2H", bytes=probe.SCORE),
            row(45, 50, 1, direction="D2H", bytes=probe.SCORE),
        ]
        self.kernels = [
            row(5, 13, 1, graph_id=1),
            row(11, 16, 1, graph_id=1),
            row(16, 20, 1, graph_id=0),
            row(20, 23, 2, graph_id=0),
            row(30, 45, 1, graph_id=2),
        ]

    def test_graph_union_excludes_direct_work_and_label_copy(self):
        result = probe.analyze(self.kernels, self.copies, True)
        self.assertEqual(result["eligible_pct"], 60)
        self.assertEqual(result["overlapped"], 1)
        self.assertAlmostEqual(result["upload_stream_kernel_ms"], 1.5e-6)
        self.assertEqual(result["image_readback_overlap_ms"], 0)
        self.assertEqual(probe.intersection(self.kernels, self.copies[:2]), 10)

    def test_reject_same_batch_overlap_and_missing_score(self):
        with self.assertRaisesRegex(ValueError, "one image"):
            probe.analyze(self.kernels, self.copies[:-1], True)
        self.copies[1].update(start_ns=30, end_ns=40)
        with self.assertRaisesRegex(ValueError, "preceding"):
            probe.analyze(self.kernels, self.copies, True)
