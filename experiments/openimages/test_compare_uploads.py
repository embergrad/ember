"""Offline contract checks for paired OI-20 upload measurements."""

from pathlib import Path
import unittest
from unittest.mock import patch

from compare import MATCH
from compare_uploads import load_pair


class UploadPairs(unittest.TestCase):
    def pair(self, arrays=(b"a", b"a"), metrics=(1, 1), same=False, api=None):
        cfg = dict.fromkeys(MATCH, "same") | dict(
            seed=42, lr=0.01, mode="graph", ember="0.4.6"
        )

        def summarize(train, test, *, pipeline):
            self.assertEqual(pipeline, "-pipeline-" in train.name)
            return (
                cfg,
                "test-hash",
                "device",
                dict(
                    train_id=train.name,
                    test_id=test.name,
                    gpu_samples=5,
                    wall_s=12,
                    warm_total_s=10,
                ),
            )

        def events(path):
            head = dict(
                kind="run",
                trainer_sha256="hash",
                mojo="1.2",
                extension_sha256="shared" if same else path.parent.name.split("-")[3],
            )
            if api and "-pipeline-train-" in path.parent.name:
                head["upload_api"] = api
            return [head, dict(kind="metric"), dict(kind="end")]

        with (
            patch("compare_uploads.summarize", side_effect=summarize),
            patch("compare_uploads.read", side_effect=events),
            patch(
                "compare_uploads.quality", side_effect=[1, metrics[0], 1, metrics[1]]
            ),
            patch("compare_uploads.checkpoint", side_effect=arrays),
        ):
            return load_pair(Path("."), "suffix", "ember", {"ember": "0.4.6"})

    def test_pair(self):
        self.assertEqual(self.pair()[-1]["wall_ratio"], 1)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.pair(arrays=(b"a", b"b"))
        with self.assertRaisesRegex(ValueError, "quality"):
            self.pair(metrics=(1, 2))

    def test_api_identifies_expected_build(self):
        api = "ember.data.BatchPipeline"
        self.assertEqual(self.pair(same=True, api=api)[-1]["wall_ratio"], 1)
        with self.assertRaisesRegex(ValueError, "same Ember"):
            self.pair(api=api)
        with self.assertRaisesRegex(ValueError, "legacy"):
            self.pair(same=True)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.pair(same=True, api="other")
