"""Focused CPU checks for matching, checkpoints and timed batches."""

import numpy as np
import pytest

import compare
import train


def test_initialization_and_bad_arrays(tmp_path):
    p = tmp_path / "weights.npz"
    a = {"p0": np.ones((3, 3), dtype=np.float32)}
    digest = train.save(p, a, classes=["a"], size=128, seed=42, epochs=0)
    info, loaded = train.load(p, ["a"])
    assert digest == info["sha256"]
    np.testing.assert_array_equal(loaded["p0"], a["p0"])
    with pytest.raises(ValueError):
        train.load(p, ["b"])
    a["p0"][0, 0] = np.inf
    with pytest.raises(ValueError):
        train.digest(a)


def test_optimizer_defaults():
    base = ["--init", "init.npz", "--run-dir", "unused"]
    assert train.parse(base).lr == 0.03
    assert train.parse(base + ["--optimizer", "Adam"]).lr == 0.001


def test_epoch_order_and_count():
    class Examples:
        def batch(self, indices):
            return (indices,)

    orders = []

    def step(indices):
        orders.append(indices)
        return 2.0, np.zeros(1, np.float32)

    stats = train.train_epoch(Examples(), step, 256, 7)
    assert len(stats["step_s"]) == 2 and stats["loss"] == 2.0
    np.testing.assert_array_equal(
        np.concatenate(orders), np.random.default_rng([42, 7]).permutation(256)
    )


def test_incomplete_run(tmp_path):
    (tmp_path / "metrics.jsonl").write_text('{"kind":"run"}\n')
    with pytest.raises(ValueError, match="Incomplete"):
        compare.summarize(tmp_path, "ember")
