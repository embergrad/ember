"""Native skip gate in test/run.py, run against a stand-in `mojo`.

Runs without Mojo or the extension: python3 -m unittest discover -s test/scripts
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RUN = Path(__file__).resolve().parents[1] / "run.py"

# Prints $FAKE_SKIP as a skip line unless built with -D EMBER_OPTIM_TEST=1
# and $FAKE_SKIP_ALWAYS is unset, then a passing suite summary.
FAKE_MOJO = """#!/bin/sh
[ "$1" = "--version" ] && { echo "Mojo 0.0.0"; exit 0; }
case " $* " in *" EMBER_OPTIM_TEST=1 "*) flagged=1 ;; esac
[ -n "$FAKE_SKIP" ] && { [ -z "$flagged" ] || [ -n "$FAKE_SKIP_ALWAYS" ]; } && echo "$FAKE_SKIP"
printf 'Total tests: 1\\nPassed: 1\\nFailed: 0\\nTest function completed!\\n'
"""

GPU = "Skipped: GPU tensors (no GPU)"
OPTIM = "Skipped enqueue failures (requires -D EMBER_OPTIM_TEST=1)"


class NativeSkipGateTest(unittest.TestCase):
    def run_suite(self, skip, **env):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mojo").mkdir()
            (root / "mojo" / "fake_test.mojo").write_text(
                "def fake_test() raises:\n    pass\n"
            )
            (root / "bin").mkdir()
            mojo = root / "bin" / "mojo"
            mojo.write_text(FAKE_MOJO)
            mojo.chmod(0o755)
            full = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("EMBER_REQUIRE_") and k != "EMBER_OPTIM_TEST"
            }
            full.update(
                PATH=f"{root / 'bin'}:{os.environ['PATH']}", FAKE_SKIP=skip, **env
            )
            return subprocess.run(
                [sys.executable, str(RUN), "--module", "x"],
                cwd=root,
                env=full,
                capture_output=True,
                text=True,
            )

    def test_gpu_skip_is_shown_and_expected_without_requirement(self):
        result = self.run_suite(GPU)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn(f"expected fake::fake_test: {GPU}", result.stdout)

    def test_hidden_gpu_fails_when_required(self):
        result = self.run_suite(GPU, EMBER_REQUIRE_GPU="1")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(f"FAILED fake::fake_test: {GPU}", result.stdout)

    def test_optim_skip_is_expected_in_normal_builds(self):
        result = self.run_suite(OPTIM, EMBER_REQUIRE_GPU="1")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn(f"expected fake::fake_test: {OPTIM}", result.stdout)

    def test_flagged_run_builds_with_the_define(self):
        result = self.run_suite(OPTIM, EMBER_OPTIM_TEST="1")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("SKIPPED 0 native case(s)", result.stdout)

    def test_flagged_run_fails_on_optim_skip(self):
        result = self.run_suite(OPTIM, EMBER_OPTIM_TEST="1", FAKE_SKIP_ALWAYS="1")
        self.assertEqual(result.returncode, 1, result.stdout)

    def test_unknown_skip_always_fails(self):
        result = self.run_suite("Skipped: slow cases")
        self.assertEqual(result.returncode, 1, result.stdout)


if __name__ == "__main__":
    unittest.main()
