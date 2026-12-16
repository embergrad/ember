"""CPU-only checks of OI-20 execution evidence and timing boundaries."""

import unittest
from unittest.mock import patch

from compare import COMPILED, TORCH_MODES, compare, validate_execution, FIXED


class Modes(unittest.TestCase):
    def test_graph_requires_fresh_parameters_and_setup_in_startup(self):
        cfg = dict(mode="cuda-graph", initial_sha256="hash")
        end = dict(
            capture_s=0.25,
            graph_replays=9750,
            warmup_steps=3,
            restored_initial_sha256="hash",
        )
        validate_execution(cfg, 1, end)
        piped = dict(end, warmup_steps=6, slot_steps=[4875, 4875], tail_steps=25)
        validate_execution(cfg, 1, piped, pipeline=True)
        for bad in [
            dict(warmup_steps=3),
            dict(slot_steps=[9750, 0]),
            dict(tail_steps=24),
        ]:
            with self.assertRaises(ValueError):
                validate_execution(cfg, 1, piped | bad, pipeline=True)
        for bad in [
            dict(capture_s=1.5),
            dict(graph_replays=9775),
            dict(warmup_steps=0),
            dict(restored_initial_sha256="changed"),
        ]:
            with self.assertRaises(ValueError):
                validate_execution(cfg, 1, end | bad)

    def test_every_compiler_mode_requires_unbroken_graph_and_callbacks(self):
        end = dict(
            unique_graphs=1,
            graph_breaks=0,
            compile_events=2,
            compile_s=3,
            elapsed_s=100,
        )
        validate_execution(dict(mode="compiled"), 1, end)
        with self.assertRaises(ValueError):
            validate_execution(dict(mode="reduce-overhead"), 1, end)
        end["cudagraph_skips"] = 0
        for mode in COMPILED:
            cfg = dict(mode=mode)
            if mode == "reduce-overhead-cl":
                with self.assertRaises(ValueError):
                    validate_execution(cfg, 1, end)
                cfg.update(
                    host_layout="NCHW",
                    gpu_layout="channels_last",
                    input_stride=[49152, 1, 384, 3],
                )
            validate_execution(cfg, 1, end)
            for bad in [
                dict(graph_breaks=1),
                dict(cudagraph_skips=-1),
                dict(unique_graphs=0),
                dict(compile_events=0),
                dict(compile_s=float("nan")),
            ]:
                with self.assertRaises(ValueError):
                    validate_execution(cfg, 1, end | bad)

    def test_all_modes_share_baseline(self):
        base = dict(
            **FIXED,
            classes=list(range(20)),
            lr=0.01,
            seed=42,
            manifest_sha256="train",
            validation_sha256="val",
            numpy="2",
        )
        configs = [dict(base, mode="graph", ember="a")] + [
            dict(
                base,
                mode=m,
                source_ember="a",
                torch="b",
                framework="pytorch",
                initial_sha256="x",
            )
            for m in TORCH_MODES
        ]

        def summarize(i):
            return configs[i], "test", "gpu", dict(wall_s=100 + i, warm_total_s=80 + i)

        pairs = [(i,) for i in range(len(configs))]
        with patch("compare.summarize", side_effect=summarize):
            results = compare(pairs)
            self.assertEqual(len(results), 7)
            self.assertEqual(
                results["PyTorch b max-autotune"]["wall_relative_to_ember"], 1.04
            )
            self.assertEqual(
                results["PyTorch b cuda-graph"]["warm_relative_to_ember"], 86 / 80
            )
            configs[-1]["initial_sha256"] = "different"
            with self.assertRaises(ValueError):
                compare(pairs)
