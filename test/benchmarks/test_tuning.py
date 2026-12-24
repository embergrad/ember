"""Profile generation and tuner regression tests. No GPU required."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import compare
import profiles as p
import tune


def item(name="Example", sms=36, rows=32):
    return p.validate(
        {
            "version": 1,
            "device": {"name": name, "sm": 120, "sms": sms},
            "settings": {**p.DEFAULTS, "conv5_rows": rows},
        }
    )


class ProfileTests(unittest.TestCase):
    def test_measured_profiles_require_exact_devices(self):
        items = p.profiles()
        fallback = {
            "pointwise_forward": 0,
            "pointwise_wgrad": 0,
            "stride2_forward": 0,
            "stride2_wgrad": 0,
            "fp32_ordered_min_k": 2048,
            "tf32_wave_eighths": 7,
            "tf32_projection_splits": 8,
            "bf16_fill_percent": 150,
            "conv3_wide_blocks": 8,
            "conv5_rows": 32,
            "wgrad_blocks_per_sm": 2,
            "wgrad_min_tiles": 8,
            "rgb3_forward": 0,
            "rgb3_wgrad": 0,
            "pool2_relu_backward": 0,
        }
        a100 = dict(
            fallback,
            pointwise_forward=1,
            pointwise_wgrad=1,
            stride2_forward=1,
            stride2_wgrad=1,
        )
        rtx_5060_ti = dict(a100, rgb3_forward=2, rgb3_wgrad=2, pool2_relu_backward=2)
        rtx_5090 = dict(rtx_5060_ti, wgrad_min_tiles=4)
        self.assertEqual(p.DEFAULTS, fallback)
        for name, sm, sms, expected in (
            ("NVIDIA A100-SXM4-80GB", 80, 108, a100),
            ("NVIDIA GeForce RTX 5060 Ti", 120, 36, rtx_5060_ti),
            ("NVIDIA GeForce RTX 5090", 120, 170, rtx_5090),
        ):
            card = {"name": name, "sm": sm, "sms": sms}
            with self.subTest(device=card):
                self.assertEqual(p.resolve(items, card), expected)

    def test_near_misses_use_fallback(self):
        items = p.profiles()
        for name, sm, sms in (
            ("NVIDIA A100-SXM4-80GB", 80, 14),
            ("NVIDIA A100-PCIE-40GB", 80, 108),
            ("NVIDIA GeForce RTX 5060", 120, 36),
            ("NVIDIA GeForce RTX 5060 Ti", 121, 36),
            ("NVIDIA GeForce RTX 5060 Ti", 120, 35),
            ("NVIDIA GeForce RTX 5060 Ti", 120, 170),
            ("NVIDIA GeForce RTX 5090 D", 120, 170),
            ("NVIDIA GeForce RTX 5090", 121, 170),
            ("NVIDIA GeForce RTX 5090", 120, 36),
            ("NVIDIA GeForce RTX 5090", 120, 169),
            ("NVIDIA GeForce RTX 5090", 120, 171),
        ):
            card = {"name": name, "sm": sm, "sms": sms}
            with self.subTest(device=card):
                self.assertIs(p.resolve(items, card), p.DEFAULTS)

    def test_cnn_settings(self):
        for key in p.OPTIONAL_SETTINGS:
            for invalid in [True, 1.0, -1, 3, "1"]:
                with self.assertRaises(ValueError):
                    p.validate(dict(item(), settings={**p.DEFAULTS, key: invalid}))

    def test_rgb3_passes(self):
        for key, op in (("rgb3_forward", 0), ("rgb3_wgrad", 2)):
            self.assertEqual(
                tune.GROUPS[key][:3],
                [f"conv {b} 3 128 16 3 1 1 {op}" for b in (128, 64, 80)],
            )

    def test_family_settings(self):
        self.assertEqual(set(tune.FAMILY_CASES), p.OPTIONAL_SETTINGS)
        for key, shapes in tune.FAMILY_CASES.items():
            self.assertEqual(tune.GROUPS[key][-len(shapes) :], shapes)
            self.assertNotIn(shapes[-1], tune.GROUPS[key][:-1])
            for value in (0, 1, 2):
                settings = {**p.DEFAULTS, key: value}
                card = dict(item(), settings=settings)
                self.assertEqual(p.resolve([card], card["device"]), settings)
                self.assertIn(
                    "_Policy(" + ", ".join(str(settings[k]) for k in p.CHOICES) + ")",
                    p.generate([card]),
                )

    def test_family_requires_full_sweep_and_holdout(self):
        key = "rgb3_forward"
        shapes = tune.GROUPS[key]
        for quick, slow, expected in (
            (True, None, 1),
            (False, shapes[-1], 1),
            (False, None, 2),
        ):

            def sample(shape, policy, cold, slow=slow):
                if policy[key] == 2:
                    self.assertFalse(quick)
                    return [120 if shape == slow else 80]
                return [100]

            args = SimpleNamespace(operation="conv", quick=quick, cold=False)
            with patch.object(tune, "GROUPS", {key: shapes}), patch("builtins.print"):
                result, _ = tune.search(args, {**p.DEFAULTS, key: 1}, {}, sample)
            self.assertEqual(result[key], expected)

    def test_legacy_cnn_profile(self):
        legacy = item()
        del legacy["settings"]["rgb3_forward"]
        del legacy["settings"]["rgb3_wgrad"]
        del legacy["settings"]["pool2_relu_backward"]
        self.assertEqual(p.resolve([legacy], legacy["device"]), p.DEFAULTS)
        self.assertEqual(p.generate([legacy]), p.generate([item()]))
        self.assertNotIn("rgb3_forward", legacy["settings"])
        del legacy["settings"]["stride2_forward"]
        with self.assertRaises(ValueError):
            p.validate(legacy)

    def test_precedence_and_fallback(self):
        exact = item()
        family = item("*", 36, 64)
        arch = item("*", 0)
        profiles = [arch, family, exact]
        device = exact["device"]
        self.assertIs(p.resolve(profiles, device), exact["settings"])
        self.assertIs(
            p.resolve(profiles, dict(device, name="Other")), family["settings"]
        )
        self.assertIs(p.resolve(profiles, dict(device, sms=42)), arch["settings"])
        self.assertIs(p.resolve(profiles, dict(device, sm=90)), p.DEFAULTS)
        self.assertEqual(p.generate(profiles), p.generate(list(reversed(profiles))))
        self.assertNotIn("getenv", p.generate(profiles))

    def test_schema(self):
        for invalid in [True, 1.0, 0, 128, "32"]:
            with self.assertRaises(ValueError):
                p.validate(dict(item(), settings={**p.DEFAULTS, "conv5_rows": invalid}))
        for invalid in [
            dict(item(), version=True),
            dict(item(), settings={}),
            dict(item(), extra=1),
        ]:
            with self.assertRaises(ValueError):
                p.validate(invalid)
        with self.assertRaises(ValueError):
            item('bad"name')
        with self.assertRaises(ValueError):
            item(sms=0)
        with self.assertRaises(ValueError):
            p.generate([item(), item()])
        with self.assertRaises(ValueError):
            p.unique_fields([("sm", 80), ("sm", 90)])

    def test_coverage(self):
        self.assertEqual(p.CHOICES.keys(), tune.GROUPS.keys())
        self.assertTrue(all(len(set(cases)) >= 3 for cases in tune.GROUPS.values()))
        self.assertEqual(p.TARGET.read_text(), p.generate(p.profiles()))

    def test_cycles(self):
        prefix = "x," * 10
        text = "\n".join([prefix + "Metric Value", prefix + '"1,200"', prefix + "300"])
        self.assertEqual(tune.profile_cycles(text), 500)
        with self.assertRaises(ValueError):
            tune.profile_cycles("no metrics")

    def test_comparison(self):
        order = []

        def sample(i, case):
            order.append(i)
            return [100 if i == 0 else 95]

        result = compare.compare("sample", 2, sample)
        self.assertEqual(order, [0, 1, 1, 0] * 2)
        self.assertEqual(result["ratio"], 0.95)
        self.assertEqual(result["paired_ratios"], [0.95] * 4)

    def test_pair_ratios_keep_candidate_second_in_reverse_order(self):
        batches = iter([[10], [20], [30], [60]])
        row = compare.compare("sample", 1, lambda *_: next(batches))
        self.assertEqual(row["paired_ratios"], [2, 0.5])
        self.assertEqual(row["paired_geomean"], 1)

    @patch("compare.subprocess.check_output")
    def test_graph_samples(self, command):
        case = compare.WGRAD_CASES[-1]
        command.return_value = "wgrad-graph 100\n" + "9.5\n" * 30
        self.assertEqual(compare.graph_samples("bench", {}, case), [9.5] * 30)
        self.assertEqual(command.call_args.args[0][1:4], ["wgrad-graph", "30", "10"])
        for output in ("2\n" * 30, "wgrad-graph 100\n" + "nan\n" * 30):
            command.return_value = output
            with self.assertRaises(ValueError):
                compare.graph_samples("bench", {}, case)
        with self.assertRaises(ValueError):
            compare.graph_samples("bench", {}, "conv 64 32 14 64 5 1 2 0")

    def test_gate(self):
        self.assertTrue(tune.qualifies([0.85, 0.99]))
        self.assertFalse(tune.qualifies([0.6, 1.01]))
        self.assertFalse(tune.qualifies([0.97, 0.97]))

    def test_cross_group_and_holdout(self):
        groups = {
            "pointwise_forward": ["conv a", "conv b", "conv c"],
            "conv5_rows": ["conv d", "conv e", "conv f"],
        }
        args = SimpleNamespace(operation="conv", quick=False, cold=True)
        for slow, expected in [("conv c", 0), ("conv f", 0), (None, 1)]:

            def sample(shape, policy, cold, slow=slow):
                self.assertEqual(policy["conv5_rows"], 32)
                if policy["pointwise_forward"]:
                    return [120 if cold and shape == slow else 80]
                return [100]

            with patch.object(tune, "GROUPS", groups), patch("builtins.print"):
                result, _ = tune.search(
                    args, p.DEFAULTS, {"block_bytes": 49152}, sample
                )
            self.assertEqual(result["pointwise_forward"], expected)
