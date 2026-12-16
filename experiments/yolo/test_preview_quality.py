"""Verify that different checkpoint sizes share the exact same test targets."""

import json

import numpy as np
import pytest

import preview_quality
from quality_data import layout


class Frame:
    ids = ["0123456789abcdef"]
    classes = [str(i) for i in range(20)]

    def __init__(self, split, size, multiscale):
        assert split == "test"
        self.manifest_sha256 = str(size)
        self.shape = layout(size, multiscale)
        self.boxes = [np.array([[0, 0.1, 0.1, 0.2, 0.2]], dtype=np.float32)]

    def __len__(self):
        return len(self.ids)


def saved(root, size):
    folder = root / str(size)
    folder.mkdir()
    cfg = dict(
        model="quality-grid",
        mode="ember",
        optimizer="Adam",
        stage="iou",
        dataset="expanded",
        size=size,
        classes=Frame.classes,
        multiscale=True,
    )
    run = dict(config=cfg, checkpoint_sha256="hash")
    metric = dict(
        epoch=10, split="test", test_sha256=str(size), map50=0, score_threshold=0.1
    )
    (folder / "metrics.jsonl").write_text(json.dumps(run) + "\n" + json.dumps(metric))
    np.save(folder / "logits.npy", np.zeros((1, *layout(size, True)), np.float32))
    return folder


def test_mixed_resolution(tmp_path, monkeypatch):
    previous, selected = saved(tmp_path, 128), saved(tmp_path, 160)
    monkeypatch.setattr(preview_quality.quality_data, "Dataset", Frame)
    monkeypatch.setattr(
        preview_quality, "render", lambda *args, **kwargs: json.dumps(kwargs["cutoffs"])
    )
    cutoffs = json.loads(preview_quality.build(previous, selected, 0.9, 0.8))
    assert any("128px" in k and v == 0.8 for k, v in cutoffs.items())
    assert any("160px" in k and v == 0.9 for k, v in cutoffs.items())
    # Reject the wrong spatial grid even if the logged AP happens to match.
    (selected / "logits.npy").write_bytes((previous / "logits.npy").read_bytes())
    with pytest.raises(ValueError, match="layout"):
        preview_quality.build(previous, selected)
