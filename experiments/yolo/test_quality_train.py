"""CPU tests for the detector trial harness."""

import numpy as np
import pytest

from quality_report import select, weights
from quality_train import (
    epoch_train,
    learning_rate,
    milestones,
    parse,
    validation_epochs,
)
from train import save


class Fixture:
    def __init__(self):
        rng = np.random.default_rng(42)
        self.images = rng.integers(0, 256, (13, 3, 8, 8), dtype=np.uint8)
        self.targets = rng.random((13, 25, 1, 1), dtype=np.float32)
        self.weights = np.ones_like(self.targets)

    def __len__(self):
        return len(self.images)


class Pipe:
    def __init__(self, dataset):
        self.dataset = dataset
        self.seen = []

    def run(self, order, fill):
        for offset in range(0, len(order), 5):
            ids = order[offset : offset + 5]
            self.seen.extend(ids)
            x = np.empty_like(self.dataset.images[ids], dtype=np.float32)
            y = np.empty_like(self.dataset.targets[ids])
            w = np.empty_like(y)
            fill(ids, x, y, w)
            np.testing.assert_array_equal(
                x, self.dataset.images[ids] * np.float32(1 / 255)
            )
            np.testing.assert_array_equal(y, self.dataset.targets[ids])
            np.testing.assert_array_equal(w, self.dataset.weights[ids] / len(ids))
            yield ids, (float(len(ids)), y)


def test_permutation_and_tail():
    ds = Fixture()
    pipe = Pipe(ds)
    stats = epoch_train(pipe, ds, dict(batch=5, dataset="original"), epoch=3)
    assert stats["samples"] == 13 and stats["steps"] == 3
    assert stats["loss"] == (5 * 5 * 2 + 3 * 3) / 13
    np.testing.assert_array_equal(
        pipe.seen, np.random.default_rng([42, 3]).permutation(13)
    )


def test_invalid_checkpoint(tmp_path):
    p = tmp_path / "best.npz"
    save(p, {"p0": np.ones(3, np.float32)}, epoch=2)
    assert weights(p)["epoch"] == 2
    with np.load(p) as before:
        metadata = before["metadata"]
    np.savez(p, metadata=metadata, p0=np.zeros(3, np.float32))
    with pytest.raises(ValueError, match="hash"):
        weights(p)


def test_validation_selection():
    a = dict(count=50000, size=128, warm_images_s=20000, best_map50=0.1)
    b = dict(count=50000, size=160, warm_images_s=12000, best_map50=0.102)
    pilot = dict(a, count=8192, best_map50=0.9)
    assert select([pilot, a, b]) is a
    b["best_map50"] = 0.103
    assert select([pilot, a, b]) is b


def test_schedule_and_eligibility():
    args = ["--run-dir", "unused"]
    for opts in (["--assignment"], ["--deeper"], ["--schedule", "--epochs", "12"]):
        with pytest.raises(SystemExit):
            parse(args + opts)
    config = dict(lr=0.001)
    assert learning_rate(config, 20) == config["lr"]
    config["schedule"] = True
    expected = [0.001] * 12 + [0.0003] * 5 + [0.0001] * 3
    assert [learning_rate(config, epoch) for epoch in range(1, 21)] == pytest.approx(
        expected
    )
    config["drops"] = [31, 44]
    assert [learning_rate(config, epoch) for epoch in range(1, 51)] == pytest.approx(
        [0.001] * 30 + [0.0003] * 13 + [0.0001] * 7
    )


def test_depth_selection():
    from depth_report import select as choose

    def row(ap, fp, recall):
        return dict(
            best_map50=ap,
            validation=dict(
                at_recall15=dict(fp_per_image=fp), at_one_fp=dict(small_recall=recall)
            ),
        )

    top = row(0.23, 0.6, 0.02)
    near = row(0.229, 0.5, 0.01)
    small = row(0.228, 0.5, 0.02)
    assert choose([top, near, small, row(0.227, 0.4, 0.05)]) is small


def test_progressive_phases():
    args = ["--run-dir", "unused"]
    for opts in (
        ["--pyramid"],
        ["--geometry"],
        ["--low-epochs", "6"],
        ["--low-epochs", "0", "--low-batch", "3"],
        ["--size", "256", "--epochs", "6", "--low-epochs", "6"],
        ["--size", "160", "--epochs", "135", "--schedule", "--low-epochs", "108"],
    ):
        with pytest.raises(SystemExit):
            parse(args + opts)
    drops = milestones(135)
    assert drops == [108, 125]
    assert validation_epochs(135, 5, 100, drops) == {0, 1, *range(5, 136, 5), 101, 108}
    cfg = dict(lr=0.001, drops=drops, schedule=True)
    assert [
        learning_rate(cfg, i) for i in [100, 101, 107, 108, 124, 125, 135]
    ] == pytest.approx([0.001, 0.001, 0.001, 0.0003, 0.0003, 0.0001, 0.0001])


def test_progressive_selection():
    from hires_report import select_phase

    low = dict(best_map50=0.25, fp_at_15=0.6, small_recall=0.04)
    high = dict(best_map50=0.252, fp_at_15=0.7, small_recall=0.08)
    assert select_phase([low, high]) is low
    high["fp_at_15"] = 0.6
    assert select_phase([low, high]) is high
    high["fp_at_15"] = None
    assert select_phase([low, high]) is low
    high["best_map50"] = 0.26
    assert select_phase([low, high]) is high
