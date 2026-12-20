"""Exercise compiler attribution and Spark runs without a GPU or Mojo install."""

import base64
import hashlib
import io
import itertools
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

OPTIM = Path(__file__).resolve().parents[2] / "benchmarks/optim"
with patch.object(sys, "path", [str(OPTIM), *sys.path]):
    import pairs
    import spark_run


class CompilerPairs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.launchers = {}
        self.drivers = {}
        for mojo, maximum in [("1.2.0", "26.7.0"), ("1.3.0", "26.8.0")]:
            venv = self.root / mojo
            launcher = venv / "bin/mojo"
            launcher.parent.mkdir(parents=True)
            launcher.write_text(f"#!{venv}/bin/python\n")
            self.launchers[mojo] = launcher
            driver = venv / "site/modular/bin/mojo"
            driver.parent.mkdir(parents=True)
            driver.write_text(f"Mojo {mojo}")
            self.drivers[mojo] = driver
            digest = hashlib.sha256(driver.read_bytes()).digest()
            record = venv / f"site/mojo_compiler-{mojo}.dist-info/RECORD"
            record.parent.mkdir()
            encoded = base64.urlsafe_b64encode(digest).decode().rstrip("=")
            record.write_text(f"modular/bin/mojo,sha256={encoded},10\n")
            (venv / "max").write_text(maximum)
        self.calls = []
        self.builds = []
        self.bad_bits = self.dropped = self.bad_graph = False

    def probe(self, cmd, *, text, env=None):
        if cmd[0] == "nvidia-smi":
            return "180.0"
        if cmd[1] == "--version":
            return Path(cmd[0]).read_text()
        venv = Path(cmd[0]).parents[1]
        self.assertEqual(env["VIRTUAL_ENV"], str(venv))
        self.assertNotIn("MODULAR_MOJO_MAX_DRIVER_PATH", env)
        self.assertNotIn("MODULAR_MOJO_MAX_IMPORT_PATH", env)
        self.assertNotIn("PYTHONPATH", env)
        maximum = (venv / "max").read_text()
        return json.dumps(
            [
                dict(env, MODULAR_MOJO_MAX_DRIVER_PATH=str(self.drivers[venv.name])),
                {"mojo": venv.name, "max": maximum, "max-core": maximum},
            ]
        )

    def test_unverified_stock(self):
        launcher = self.launchers["1.3.0"]
        with patch.object(spark_run.subprocess, "check_output", self.probe):
            (launcher.parents[1] / "max").write_text("26.7.0")
            with self.assertRaisesRegex(ValueError, "Unverified"):
                spark_run.mojo_compiler(launcher, stock=True)
            (launcher.parents[1] / "max").write_text("26.8.0")
            self.drivers["1.3.0"].write_text("Mojo 1.3.0 (modified)")
            with self.assertRaisesRegex(ValueError, "Unverified"):
                spark_run.mojo_compiler(launcher, stock=True)

    def checkout(self, revision, dest):
        dest.mkdir(parents=True)
        return dict(
            name="ember",
            version="0.5.3",
            describe=revision,
            source=revision,
            state=dict(commit=revision, dirty=False),
            ember_source_sha256=revision,
        )

    def compile(self, cmd, *, check, env, cwd):
        self.assertEqual(cmd[0], env["MODULAR_MOJO_MAX_DRIVER_PATH"])
        self.assertEqual(env["EMBER_QUEUE_JOB"], os.environ["EMBER_QUEUE_JOB"])
        self.builds.append((cwd.name, cmd[0], env["MODULAR_CACHE_DIR"]))
        Path(cmd[-1]).write_text(cmd[0] + Path(cmd[-1]).name)

    def execute(self, cmd, env):
        binary, warmup, updates, rounds, mode, *cases = cmd
        self.assertEqual(env["EMBER_QUEUE_JOB"], os.environ["EMBER_QUEUE_JOB"])
        arm = Path(binary).parent.name
        driver = env["MODULAR_MOJO_MAX_DRIVER_PATH"]
        self.assertIn((arm, driver, env["MODULAR_CACHE_DIR"]), self.builds)
        traced = "SPARK_TRACE" in env
        self.assertEqual(traced, binary.endswith("-trace"))
        warmup, updates, rounds = map(int, (warmup, updates, rounds))
        self.calls.append((arm, mode, rounds, traced))
        outcome = spark_run.Outcome()
        graph = int(mode == "graph")
        kernels = []
        for i, size in enumerate(cases[1::2]):
            for r in range(rounds):
                ns = (99999 if traced else 3000) * updates
                outcome.lines.append(("now", f"run {i} {graph} {r} {ns}"))
            if traced:
                kernel = dict(
                    step_id=2 * i + graph + 1,
                    duration_ns=1200,
                    graph_id=graph,
                    graph_node_id=0 if self.bad_graph else graph,
                )
                kernels.extend([kernel] * updates)
            steps = warmup + updates * max(1, rounds)
            bits = 123 + int(self.bad_bits and arm == "candidate")
            error = "0.0" if arm == "baseline" else "0"
            outcome.lines.append(
                ("now", f"verified {i} {graph} {steps} {size} {error} {bits}")
            )
        if traced:
            kernels.append(
                dict(kernels=len(kernels), failed=False, dropped=int(self.dropped))
            )
            Path(env["SPARK_TRACE"]).write_text("\n".join(map(json.dumps, kernels)))
        outcome.ended = outcome.started
        return outcome

    def compare(
        self, sources=("port", "port"), candidate="1.3.0", preset="kernels", trials=1
    ):
        argv = [
            "pairs.py",
            *sources,
            "--mojo",
            str(self.launchers["1.2.0"]),
            "--mojo",
            str(self.launchers[candidate]),
            "--group",
            "compare",
            "--runs",
            str(self.root),
            "--preset",
            preset,
            "--trials",
            str(trials),
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.dict(
                os.environ,
                EMBER_QUEUE_JOB=os.environ.get("EMBER_QUEUE_JOB", "unit"),
                MODULAR_MOJO_MAX_DRIVER_PATH="wrong",
                MODULAR_MOJO_MAX_IMPORT_PATH="wrong",
                SPARK_TRACE="wrong",
            ),
            patch.object(pairs, "ROOT", self.root),
            patch.object(pairs, "checkout", self.checkout),
            patch.object(pairs.subprocess, "check_output", self.probe),
            patch.object(pairs.subprocess, "run", self.compile),
            patch.object(pairs, "execute", self.execute),
            patch.object(pairs, "telemetry", return_value=nullcontext()),
            patch.object(spark_run, "repo_name", return_value="spark"),
            patch.object(spark_run, "repo_state", return_value={}),
            patch.object(spark_run, "hardware", return_value={}),
            patch.object(spark_run, "check_dashboard", return_value=None),
            redirect_stdout(io.StringIO()) as log,
        ):
            pairs.main()
        return log.getvalue()

    def test_compilers_rotate_after_preflight(self):
        summary = self.compare(trials=6)
        self.assertIn("3.000   1.200", summary)
        self.assertEqual(len(self.builds), 4)
        self.assertNotEqual(self.builds[0][2], self.builds[2][2])
        self.assertEqual([c[2] for c in self.calls[:8]], [0] * 8)
        self.assertTrue(all(c[2] > 0 for c in self.calls[8:]))
        targets, controls = pairs.load_group(self.root / "compare")
        self.assertEqual(len(targets), 36)
        orders = [[None] * 3 for _ in range(6)]
        for run_id, trace in targets.items():
            head = trace[0]
            config = head["config"]
            arm = config["arm"]
            orders[config["pair"] - 1][config["position"]] = arm
            version = "1.3.0" if arm == "candidate" else "1.2.0"
            compiler = head["compiler"]
            self.assertEqual(compiler["version"], version)
            self.assertEqual(
                compiler["binary_sha256"], spark_run.sha256(self.drivers[version])
            )
            self.assertEqual(controls[run_id][0]["compiler"], compiler)
            for events, name in [(trace, "bench-trace"), (controls[run_id], "bench")]:
                built = "baseline" if arm == "repeat" else arm
                binary = self.root / "build/optim/compare" / built / name
                self.assertEqual(
                    events[0]["config"]["binary_sha256"], spark_run.sha256(binary)
                )
                self.assertEqual(events[-1]["status"], "completed")
                self.assertEqual("elapsed_ns" in events[1], name == "bench")
                self.assertEqual("device_sum_ns" in events[1], name == "bench-trace")
        self.assertCountEqual(
            map(tuple, orders),
            itertools.permutations(["baseline", "candidate", "repeat"]),
        )

    def test_port_uses_one_driver_and_repeats_even_short_preset(self):
        self.compare(("b7e6fbd", "port"), "1.2.0", "pairs")
        self.assertEqual(
            {driver for _, driver, _ in self.builds}, {str(self.drivers["1.2.0"])}
        )
        self.assertEqual(len(self.calls), 8 + 3 * 2 * 2)

    def test_cannot_change_source_and_compiler(self):
        with self.assertRaisesRegex(ValueError, "same 1.2 driver"):
            self.compare(("b7e6fbd", "port"))
        self.assertFalse(self.builds)

    def test_cannot_compare_identical_drivers_by_mistake(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.compare(candidate="1.2.0")
        self.assertFalse(self.builds)

    def test_wrong_output_aborts_before_timing(self):
        self.bad_bits = True
        with self.assertRaisesRegex(RuntimeError, "values differ"):
            self.compare()
        self.assertTrue(all(c[2] == 0 for c in self.calls))
        self.assertEqual(self.calls[-1], ("candidate", "eager", 0, False))
        self.assertTrue(
            any(
                spark_run.read_events(p)[-1]["status"] == "failed"
                for p in (self.root / "compare").iterdir()
            )
        )

    def test_drop_aborts_before_timing(self):
        self.dropped = True
        with self.assertRaisesRegex(RuntimeError, "incomplete Spark trace"):
            self.compare()
        self.assertTrue(all(c[2] == 0 for c in self.calls))

    def test_missing_graph_attribution_aborts_before_timing(self):
        self.bad_graph = True
        with self.assertRaisesRegex(RuntimeError, "graph attribution"):
            self.compare()
        self.assertTrue(all(c[2] == 0 for c in self.calls))
