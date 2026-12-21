"""Exercise the paired scheduler runs without a compiler, collector or GPU."""

import io
import json
import os
import struct
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import test_compiler_pairs
from test_compiler_pairs import pairs, spark_run


class SchedulerPairs(unittest.TestCase):
    def setUp(self):
        self.fake = test_compiler_pairs.CompilerPairs()
        self.fake.setUp()
        self.addCleanup(self.fake.doCleanups)
        self.group = self.fake.root / "stable"
        self.shift = False
        self.step_copies = 0

    def execute(self, cmd, env):
        strategy, interval = cmd[-2], int(cmd[-1])
        outcome = self.fake.execute(cmd[:-2], env)
        warmup, updates, rounds = map(int, cmd[1:4])
        cases = cmd[5:-2:2]
        rate = 1 / 256
        bits = []
        for t in range(warmup + updates * max(1, rounds)):
            if t and not t % interval:
                rate *= 4095 / 4096
            bits.append(str(int.from_bytes(struct.pack(">d", rate), "big")))
        if strategy == "step" and self.shift:
            bits[0] = bits[1]
        for i in range(len(cases)):
            outcome.lines.append(("now", f"rates {i} " + " ".join(bits)))
        if "SPARK_TRACE" in env:
            path = Path(env["SPARK_TRACE"])
            self.assertEqual(env["SPARK_MEMCPY"], "1")
            path.with_name("memcpy.jsonl").write_text(
                json.dumps(dict(step_id=self.step_copies))
                + "\n"
                + json.dumps(
                    dict(
                        copies=1, step_copies=self.step_copies, dropped=0, failed=False
                    )
                )
            )
            rows = list(map(json.loads, path.read_text().splitlines()))
            summary = rows.pop()
            for k in rows:
                k["external_id"] = 3 if k["graph_id"] else 7
            for i, opt in enumerate(cases):
                if interval == 16:
                    # CUDA memsets do not appear in Spark's kernel stream.
                    continue
                write = dict(
                    step_id=2 * i + int(cmd[4] == "graph") + 1,
                    duration_ns=1000 if strategy == "step" else 100,
                    external_id=17 if strategy == "step" else 0,
                    graph_id=0,
                    graph_node_id=0,
                )
                rows.extend(
                    [write] * (updates // interval) * (2 if opt == "adam" else 1)
                )
            summary["kernels"] = len(rows)
            path.write_text("\n".join(map(json.dumps, [*rows, summary])))
        return outcome

    def compare(self, preset="scheduler", version="1.3.0"):
        fake = self.fake
        argv = [
            "pairs.py",
            "stable",
            "--mojo",
            str(fake.launchers[version]),
            "--group",
            self.group.name,
            "--runs",
            str(fake.root),
            "--preset",
            preset,
        ]
        short = dict(pairs.PRESETS[preset], warmup=16, updates=32, rounds=2)
        with (
            patch.object(sys, "argv", argv),
            patch.dict(
                os.environ, EMBER_QUEUE_JOB=os.environ.get("EMBER_QUEUE_JOB", "unit")
            ),
            patch.dict(pairs.PRESETS, {preset: short}),
            patch.object(pairs, "ROOT", fake.root),
            patch.object(pairs, "checkout", fake.checkout),
            patch.object(pairs.subprocess, "check_output", fake.probe),
            patch.object(pairs.subprocess, "run", fake.compile),
            patch.object(pairs, "execute", self.execute),
            patch.object(pairs, "telemetry", return_value=nullcontext()),
            patch.object(spark_run, "repo_name", return_value="spark"),
            patch.object(spark_run, "repo_state", return_value={}),
            patch.object(spark_run, "hardware", return_value={}),
            patch.object(spark_run, "check_dashboard", return_value=None),
            redirect_stdout(io.StringIO()) as log,
        ):
            result = pairs.main()
        return result, log.getvalue()

    def test_same_build_manual_repeat_and_step(self):
        result, log = self.compare()
        self.assertEqual(result, 0)
        # Device time differs by far more than 5%; untraced wall time agrees.
        self.assertEqual(log.count("within 5% budget"), 8)
        self.assertIn("3.000   2.200", log)
        self.assertEqual(len(self.fake.builds), 2)
        self.assertEqual([c[2] for c in self.fake.calls[:8]], [0] * 8)
        targets, controls = pairs.load_group(self.group)
        self.assertEqual(len(targets), 36)
        hashes = set()
        for run_id, events in targets.items():
            config = events[0]["config"]
            schedule = config["schedule"]
            hashes.add(controls[run_id][0]["config"]["binary_sha256"])
            self.assertEqual(
                schedule["strategy"],
                "step" if config["arm"] == "candidate" else "manual",
            )
            self.assertEqual(schedule, controls[run_id][0]["config"]["schedule"])
            self.assertEqual(events[1]["write_kernels"], 64)
            self.assertEqual(events[3]["write_kernels"], 128)
        self.assertEqual(len(hashes), 1)

    def test_sparse_memsets_are_not_counted_as_kernels(self):
        _, log = self.compare("sparse")
        self.assertNotIn("budget", log)
        targets, _ = pairs.load_group(self.group)
        for events in targets.values():
            self.assertEqual(events[1]["write_kernels"], 0)
            self.assertEqual(events[3]["write_kernels"], 0)

    def test_copy_in_window_aborts_before_timing(self):
        self.step_copies = 1
        with self.assertRaisesRegex(RuntimeError, "scheduler copy trace"):
            self.compare("sparse")
        self.assertTrue(all(c[2] == 0 for c in self.fake.calls))

    def test_bad_rate_aborts_before_timing_even_when_final_bits_match(self):
        self.shift = True
        with self.assertRaisesRegex(RuntimeError, "used incorrect rates"):
            self.compare()
        self.assertTrue(all(c[2] == 0 for c in self.fake.calls))

    def test_reject_writes_in_graph_or_on_unchanged_steps(self):
        schedule = dict(strategy="step", interval=16)
        write = dict(external_id=17, graph_id=0, graph_node_id=0)
        for rows in ([write, write], [dict(write, graph_id=1)]):
            with self.assertRaisesRegex(RuntimeError, "writes outside replay"):
                pairs.split_writes(rows, "sgd", schedule, 15, 2)

    def test_stable_requires_stock_13(self):
        with self.assertRaisesRegex(ValueError, "stock Mojo 1.3.0"):
            self.compare(version="1.2.0")
        self.assertFalse(self.fake.builds)

    def test_unchanged_path_allows_alpha_vs_stable_on_13(self):
        compiler = dict(version="1.3.0", binary_sha256="driver")
        alpha, stable = [
            dict(
                compiler=compiler,
                revision=self.fake.checkout(name, self.fake.root / name),
            )
            for name in ("alpha", "stable")
        ]
        pairs.check_pair(alpha, stable)
        stable["compiler"] = dict(compiler, binary_sha256="other")
        with self.assertRaisesRegex(ValueError, "same 1.3 driver"):
            pairs.check_pair(alpha, stable)


class Budget(unittest.TestCase):
    def verdict(self, candidate, repeat=(100,) * 6, baseline=(100,) * 6):
        def rows(wall):
            return {i: (w, 1) for i, w in enumerate(wall, 1)}

        arms = dict(
            baseline=rows(baseline), candidate=rows(candidate), repeat=rows(repeat)
        )
        table = {("sgd", mode): arms for mode in pairs.MODES}
        with redirect_stdout(io.StringIO()):
            return pairs.scheduler_budget(
                table, dict(trials=6, cases=[dict(case="sgd")])
            )

    def test_budget_inclusive_and_paired(self):
        self.assertEqual(self.verdict([105] * 6), 0)
        self.assertEqual(self.verdict([106] * 6), 1)
        base = [100, 100, 100, 200, 200, 200]
        # Ratio of medians is 1.0, but four paired samples are 10% slower.
        self.assertEqual(self.verdict([110, 110, 110, 190, 190, 220], base, base), 1)

    def test_repeat_noise_or_missing_pairs_requires_rerun(self):
        self.assertEqual(self.verdict([100] * 6, [95, 105] * 3), 2)
        self.assertEqual(self.verdict([110] * 6, [94] * 6), 2)
        self.assertEqual(self.verdict([100] * 6, [100] * 5), 2)
        self.assertEqual(self.verdict([100] * 5), 2)
