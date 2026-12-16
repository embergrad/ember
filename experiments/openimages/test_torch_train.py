"""Offline contracts and an opt-in OI-Small parity check for PyTorch."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from torch_train import MODEL, SEED, SIZE, Parameters, digest, parse_args, read_initial


class Contracts(unittest.TestCase):
    def test_pipeline_is_training_only(self):
        opts = ["--init", "init.npz", "--run-dir", "unused", "--pipeline"]
        self.assertTrue(parse_args(opts + ["--mode", "cuda-graph"]).pipeline)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(
                opts + ["--evaluate-test", "last.npz", "--full", "--confirm-full"]
            )

    def test_requires_full_opt_in(self):
        opts = ["--init", "init.npz", "--run-dir", "unused"]
        self.assertFalse(parse_args(opts).full)
        for extra in (["--full"], ["--confirm-full"], ["--evaluate-test", "last.npz"]):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(opts + extra)

    def test_corrupted_initial_state(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "initial.npz"
            state = {"p0": np.ones((3, 5), np.float32)}
            meta = dict(model=MODEL, seed=SEED, image_size=SIZE, sha256=digest(state))
            np.savez(path, metadata=json.dumps(meta), **state)
            self.assertEqual(read_initial(path)[0], meta)
            state["p0"][1, 0] = 0
            np.savez(path, metadata=json.dumps(meta), **state)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_initial(path)

    def test_layout_and_values(self):
        from torch import nn

        model = nn.Sequential(
            nn.Conv2d(3, 4, 3),
            nn.Conv2d(4, 5, 3),
            nn.Conv2d(5, 6, 3),
            nn.Linear(6, 7),
            nn.Linear(7, 8),
        )
        shapes = [
            (4, 3, 3, 3),
            (4,),
            (5, 4, 3, 3),
            (5,),
            (6, 5, 3, 3),
            (6,),
            (7, 6),
            (1, 7),
            (8, 7),
            (1, 8),
        ]
        state = {
            f"p{i}": np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            for i, shape in enumerate(shapes)
        }
        params = Parameters(model)
        params.load_state_dict(state)
        self.assertEqual(digest(params.state_dict()), digest(state))
        np.testing.assert_array_equal(model[3].weight.detach().numpy(), state["p6"])
        np.testing.assert_array_equal(model[4].bias.detach().numpy(), state["p9"][0])
        with self.assertRaisesRegex(ValueError, "p6"):
            params.load_state_dict(dict(state, p6=state["p6"].T))


@unittest.skipUnless(
    os.environ.get("OI_TORCH_INIT"), "needs GPU, pilot and exported seed"
)
class PipelineParity(unittest.TestCase):
    def test_slots_and_partial_tail(self):
        import torch
        from torch_train import Batch, make_model, training_pipeline, run_split, Dataset

        _, initial = read_initial(os.environ["OI_TORCH_INIT"])
        ds = Dataset(size=SIZE, pilot=True)
        order = np.random.default_rng(SEED).permutation(848)
        for mode in ("cuda-graph", "eager", "reduce-overhead-cl", "reduce-overhead"):
            cl = mode == "reduce-overhead-cl"
            for enabled in (False, True):
                net, params = make_model(initial)
                if cl:
                    net.to(memory_format=torch.channels_last)
                batches = {
                    128: Batch(net, 128, True, mode, channels_last=cl),
                    80: Batch(net, 80, True, "eager", channels_last=cl),
                }
                if not enabled:
                    expected = run_split(ds, order, batches, 128)
                    final_digest = digest(params.state_dict())
                else:
                    with training_pipeline(net, batches, mode) as pipe:
                        result = run_split(ds, order, batches, 128, pipeline=pipe)
                        self.assertEqual(
                            [
                                batches[128].slot_steps,
                                pipe.alternate.slot_steps,
                                batches[80].slot_steps,
                            ],
                            [3, 3, 1],
                        )
                    self.assertEqual(result["loss"], expected["loss"], mode)
                    self.assertEqual(result["confusion"], expected["confusion"], mode)
                    self.assertEqual(digest(params.state_dict()), final_digest, mode)
                    print(
                        "Verified double-buffered parity",
                        mode,
                        final_digest,
                        flush=True,
                    )


@unittest.skipUnless(
    os.environ.get("OI_TORCH_SMOKE") == "1", "needs pilot data and a GPU"
)
class Parity(unittest.TestCase):
    def test_graph_replay_across_partial_batch(self):
        import torch
        from torch_train import Batch, make_model, export_initial
        from loader import Dataset

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "seed.npz"
            export_initial(path)
            info, initial = read_initial(path)
        ds = Dataset(size=SIZE)
        eager, e = make_model(initial)
        replay, r = make_model(initial)
        graph = Batch(replay, 128, True, "cuda-graph")
        self.assertEqual(graph.restored, info["sha256"])
        self.assertTrue(all(p.grad is None for p in replay.parameters()))
        expected = Batch(eager, 128, True, "eager")
        previous = graph.restored
        for offset, n in ((0, 128), (128, 128), (256, 80), (336, 128)):
            data = ds.batch(np.arange(offset, offset + n))
            y = (expected if n == 128 else Batch(eager, n, True, "eager"))(*data)
            z = (graph if n == 128 else Batch(replay, n, True, "eager"))(*data)
            self.assertAlmostEqual(y[0], z[0], places=5)
            np.testing.assert_array_equal(y[1], z[1])
            actual = r.state_dict()
            self.assertNotEqual(digest(actual), previous)
            previous = digest(actual)
            for name, p in e.state_dict().items():
                torch.testing.assert_close(actual[name], p)
        self.assertEqual(graph.replays, 3)

    def test_one_pilot_subset(self):
        from torch_train import COMPILE_MODES

        modes = ("eager", "cuda-graph", *COMPILE_MODES)
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def run(script, *args):
                subprocess.run([sys.executable, here / script, *args], check=True)

            initial = root / "initial.npz"
            repeat = root / "repeat.npz"
            for dest in (initial, repeat):
                run("torch_train.py", "--export-init", dest)
            info, weights = read_initial(initial)
            self.assertEqual(info, read_initial(repeat)[0])
            run(
                "train.py",
                "--limit",
                "336",
                "--size",
                "128",
                "--run-dir",
                root / "ember",
            )
            for mode in modes:
                run(
                    "torch_train.py",
                    "--init",
                    initial,
                    "--mode",
                    mode,
                    "--run-dir",
                    root / mode,
                )

            losses, updates = [], []
            for mode in ("ember", *modes):
                log = [
                    json.loads(row)
                    for row in (root / mode / "metrics.jsonl").read_text().splitlines()
                ]
                self.assertEqual(log[-1]["step"], 3)
                self.assertEqual(log[1]["samples"], 336)
                losses.append(log[1]["loss"])
                if mode in COMPILE_MODES:
                    self.assertGreaterEqual(log[-1]["unique_graphs"], 1)
                    self.assertEqual(log[-1]["graph_breaks"], 0)
                if mode == "cuda-graph":
                    self.assertEqual(log[-1]["graph_replays"], 2)
                    self.assertEqual(log[-1]["restored_initial_sha256"], info["sha256"])
                with np.load(root / mode / "last.npz", allow_pickle=False) as ckpt:
                    updates.append(
                        np.concatenate(
                            [(ckpt[k] - a).ravel() for k, a in weights.items()]
                        )
                    )
            # BF16 kernels can round differently. Check overall loss and update direction.
            np.testing.assert_allclose(losses, losses[0], rtol=0.02)
            baseline = updates[0] / np.linalg.norm(updates[0])
            for update in updates[1:]:
                self.assertGreater(
                    float(baseline @ update / np.linalg.norm(update)), 0.95
                )
