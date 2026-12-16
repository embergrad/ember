"""CPU rejection checks for OI-20 operation attribution."""

import unittest
from unittest.mock import patch

from conv_report import report
from pool_report import region


def kernel(name, operation):
    return dict(name=name, operation=operation, duration_ns=100)


def eager():
    rows = []
    for symbol in ("gemm__gemm", "conv_tensor", "conv_tensor"):
        rows.extend(
            [
                kernel(symbol, "conv2d"),
                kernel("elementwise", "relu_"),
                kernel("pool__forw", "max_pool2d"),
            ]
        )
    for layer in (2, 1, 0):
        rows.append(kernel("pool__back", "max_pool2d_backward"))
        rows.append(kernel("elementwise", "backward"))
        gradients = (
            ["conv_tensor"] * 3 + ["gemm__add_"]
            if layer
            else ["conv__weig", "conv__sum_"]
        )
        rows.extend(
            kernel(n, "conv2d_backward") for n in gradients + ["reduce__ch"] * 2
        )
    return rows


class AttributionTest(unittest.TestCase):
    def test_reverse_stage_order(self):
        self.assertEqual(
            region(eager(), "ember", False),
            [[1, 2, 25, 26], [4, 5, 17, 18], [7, 8, 9, 10]],
        )

    def test_wrong_threshold_label(self):
        rows = eager()
        rows[10]["operation"] = "relu_"
        with self.assertRaisesRegex(ValueError, "labels"):
            region(rows, "ember", False)

    def test_unexpected_weight_helper(self):
        rows = eager()
        rows[14]["name"] = "unrelated"
        cfg = dict(backend="ember", mode="eager", batch_size=80)
        with patch("conv_report.read", return_value=(cfg, [rows])):
            with self.assertRaisesRegex(ValueError, "unexpected kernel 14"):
                report("probe", "ember", "eager", 80)
