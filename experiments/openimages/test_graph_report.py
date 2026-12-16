"""CPU regression tests for the CUDA graph timing analysis."""

import unittest

from graph_report import gaps, inspect


def kernel(start, end, graph=0):
    return dict(start_ns=start, end_ns=end, graph_id=graph, name="test")


class CoverageTest(unittest.TestCase):
    def test_overlap_nested_reordered(self):
        rows = [kernel(5, 6), kernel(0, 10), kernel(9, 12), kernel(15, 20)]
        self.assertEqual(gaps(rows), 3)
        self.assertEqual(gaps(rows, 11, 14), 2)
        self.assertEqual(gaps(rows, 15, 12), 0)

    def test_between_graphs_excludes_eager_kernel(self):
        rows = [kernel(0, 10, 4), kernel(11, 13), kernel(16, 23, 8)]
        self.assertEqual(gaps(rows, 10, 16), 4)

    def test_unexpected_graph_id(self):
        rows = [kernel(0, 10, 4), kernel(11, 13), kernel(16, 23, 4)]
        with self.assertRaises(ValueError):
            inspect("split", [rows], [1, -1, 1])
