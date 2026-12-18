"""Use the published reference and small local fixtures, without a GPU."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import benchmark_metadata
import gpu_submission as submission


class ProvenanceTest(unittest.TestCase):
    def test_legacy_wheel_with_active_sdk(self):
        with (
            patch.dict(os.environ, MODULAR_MOJO_MAX_DRIVER_PATH="/sdk/mojo"),
            patch("subprocess.check_output", return_value="Mojo 1.2.0+ember.5 (abc)"),
        ):
            self.assertEqual(
                benchmark_metadata.compiler_metadata(SimpleNamespace()),
                {"mojo": "1.2.0+ember.5"},
            )

    def test_pre_selector_template_was_not_packaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sources.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("scripts/map_generic.mojo.in", b"standalone prototype")
                archive.writestr("python/ember/__init__.py", b"library")
            with ZipFile(path) as archive:
                self.assertEqual(
                    submission.archive_sources(archive, checkout=True),
                    {"__init__.py": b"library"},
                )

    def test_selected_compiler(self):
        chosen = SimpleNamespace(
            check_driver=lambda: None, version="1.2.0+ember.5", generic=True
        )
        self.assertEqual(
            benchmark_metadata.compiler_metadata(SimpleNamespace(_selection=chosen)),
            {"mojo": "1.2.0+ember.5", "map_backend": "generic"},
        )

    def test_wheel_and_checkout_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (*submission.EXTRA_SOURCES.values(), "ember/__init__.py"):
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_text(name)
            expected = benchmark_metadata.fingerprint(root / "ember")
            for checkout in (False, True):
                with ZipFile(root / "sources.zip", "w") as archive:
                    for source, target in submission.EXTRA_SOURCES.items():
                        archive.write(root / target, source if checkout else target)
                    archive.write(
                        root / "ember/__init__.py",
                        "python/ember/__init__.py" if checkout else "ember/__init__.py",
                    )
                with ZipFile(root / "sources.zip") as archive:
                    files = submission.archive_sources(archive, checkout=checkout)
                self.assertEqual(submission.source_hash(files), expected)
            for name in submission.EXTRA_SOURCES.values():
                (root / name).write_text("changed")
                self.assertNotEqual(
                    benchmark_metadata.fingerprint(root / "ember"), expected
                )
                (root / name).write_text(name)


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.docs = submission.ROOT / "docs/performance"
        report = next(
            (self.docs / "results").glob("2026-12-13-*-0.3.8-*/metadata.json")
        )
        self.meta = json.loads(report.read_text())
        self.meta.update(schema=2, base_version="0.3.8", pull_request=None)
        self.meta["build"], data = submission.identity(self.meta)
        (self.folder / "source.patch").write_bytes(data)
        self.xml = self.folder / "gpu-tests.xml"
        self.xml.write_text(
            "<testsuite>"
            + "".join(f'<testcase name="case{i}"/>' for i in range(28))
            + '<testcase name="test_replay_long_k_mlp"/></testsuite>'
        )
        self.meta["gpu_tests"] = submission.test_evidence(self.folder)
        (self.folder / "metadata.json").write_text(json.dumps(self.meta))
        (self.folder / "measurements.json").write_text(
            json.dumps(submission.measurements(self.folder))
        )

    def test_release(self):
        self.assertEqual(submission.validate(self.folder, self.meta), "official")
        self.assertEqual(self.meta["build"]["profile"], "matched")
        self.assertNotIn("rgb3_forward", self.meta["build"]["settings"])
        self.assertNotIn("rgb3_wgrad", self.meta["build"]["settings"])
        submission.check_site()

    def test_runner_and_test_suite_compatibility(self):
        current = submission.digest(submission.ROOT / "benchmarks/train_gpu.py")
        self.meta["runner_sha256"] = current
        self.assertTrue(submission.release_match(self.meta))
        self.assertIn(b"ember.Tape(", submission.gpu_test_source(self.meta))
        self.meta["ember_source_sha256"] = "0" * 64
        self.assertIn(b"ember.autograd.Tape(", submission.gpu_test_source(self.meta))

    def test_changed_input(self):
        (self.folder / "case.jsonl").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Measurement files"):
            submission.validate(self.folder, self.meta)

    def test_changed_patch(self):
        (self.folder / "source.patch").write_text("different")
        with self.assertRaisesRegex(ValueError, "differs from Git"):
            submission.validate(self.folder, self.meta)

    def test_skipped_test(self):
        self.xml.write_text(
            self.xml.read_text().replace(
                'name="case1"/>', 'name="case1"><skipped/></testcase>'
            )
        )
        with self.assertRaisesRegex(ValueError, "no skips"):
            submission.validate(self.folder, self.meta)

    def test_same_version_rebuild_and_pr(self):
        self.meta.update(ember_wheel_sha256="b" * 64, gpu="New GPU")
        evidence, _ = submission.identity(self.meta)
        self.assertEqual(evidence["kind"], "development")
        self.assertEqual(evidence["profile"], "general")
        self.meta["pull_request"] = 42
        self.assertEqual(submission.identity(self.meta)[0]["kind"], "community")
        with self.assertRaisesRegex(ValueError, "differs from Git"):
            submission.validate(self.folder, self.meta)
        self.meta["ember_source_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "claimed source"):
            submission.identity(self.meta)

    def test_placement(self):
        for kind in ("community", "development"):
            with self.assertRaises(ValueError):
                submission.check_destination(self.docs / "results", kind, False)
        with self.assertRaises(ValueError):
            submission.check_destination(self.docs / "results", "official", True)
        with self.assertRaises(ValueError):
            submission.check_destination(self.docs / "development", "community", False)
        submission.check_destination(self.docs / "development", "development", False)
        submission.check_destination(self.folder, "community", False)

    def test_altered_reference_runner(self):
        with (
            patch.dict(self.meta, runner_sha256="1" * 64),
            self.assertRaisesRegex(ValueError, "protocol"),
        ):
            submission.identity(self.meta)
