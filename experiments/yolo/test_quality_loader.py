"""Exact CPU comparisons of the optional OI-20 batch writer and NumPy."""

import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from quality_data import Dataset, layout
from quality_loader import Loader
from test_quality_data import fixture


@pytest.fixture
def library():
    if "OI_LOADER_LIB" not in os.environ:
        pytest.skip("Set OI_LOADER_LIB to a local build of loader.cpp")
    return os.environ["OI_LOADER_LIB"]


def assert_equal(a, b):
    for left, right in zip(a, b, strict=True):
        np.testing.assert_array_equal(left.view(np.uint32), right.view(np.uint32))


@pytest.mark.parametrize("workers", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", ["plain", "mirror", "geometry"])
@pytest.mark.parametrize(
    "multi,assignment", [(False, False), (True, False), (True, True)]
)
def test_equivalence(library, monkeypatch, workers, mode, multi, assignment):
    monkeypatch.setenv("OI_LOADER_WORKERS", str(workers))
    ds = fixture(multi, mode != "plain", assignment)
    ds.geometric = mode == "geometry"
    # Include repeated and reversed IDs and every possible partial worker count.
    ids = np.resize(np.array([2, 0, 1], np.int32), 19)[::-1]
    tests = [
        (ids[:n], epoch)
        for n, epoch in [(1, 0), (2, 1), (3, 2), (7, 5), (16, 1), (19, 7)]
    ]
    reference = [ds.batch(ix, epoch) for ix, epoch in tests]
    ds._loader = Loader(library, ds._annotations)
    try:
        for (ix, epoch), expected in zip(tests, reference, strict=True):
            assert_equal(ds.batch(ix, epoch), expected)
    finally:
        ds.close()
    assert ds._loader._pool is None


@pytest.mark.parametrize("size", [128, 160, 256, 320, 448])
def test_geometry_edges(library, size):
    ds = fixture(True, True, True)
    ds.geometric = True
    ds.size = size
    ds.shape = layout(size, True)
    ds.images = np.arange(3 * 3 * size * size, dtype=np.uint8).reshape(3, 3, size, size)
    ds._annotations = [
        [[0, 0.4, 0.4, 0.5, 0.5], [1, 0.41, 0.41, 0.49, 0.49], [2, 0.8, 0.8, 1, 1]],
        [[2, 0.0, 0.0, 0.01, 0.01]],
        [[3, 0.1, 0.25, 0.35, 0.75], [4, 0.3, 0.2, 0.4, 0.3]],
    ]
    ds._epoch = 2
    ds._windows = np.array(
        [[size, -3, 3], [size - 16, 3, 3], [size - 7, 1, -1]], np.int64
    )
    ds._random = np.array([[0.9, 1], [0.8, 0], [0.1, 0.5]], np.float32)
    ids = np.arange(3)
    ref = ds.batch(ids, 2)
    ds._loader = Loader(library, ds._annotations)
    try:
        assert_equal(ds.batch(ids, 2), ref)
    finally:
        ds.close()


def test_guards(library):
    ds = fixture(True, True, True)
    loader = Loader(library, ds._annotations)
    ids = np.arange(3, dtype=np.int64)
    x, y, w = ds.batch(ids)
    flags = np.zeros(3, np.bool_)
    gains = np.full(3, 1 / 255, np.float32)
    windows = np.tile(np.array([128, 0, 0], np.int64), (3, 1))
    args = [ds, ids, x, y, w, flags, gains, windows]
    for i, bad in [
        (1, ids.astype(np.int32)),
        (1, ids[::-1]),
        (2, x[:-1]),
        (2, x[..., ::-1]),
        (3, y.astype(np.float64)),
        (4, y),
        (4, x.ravel()[: w.size].reshape(w.shape)),
        (5, flags.view(np.uint8)),
        (6, x.ravel()[:3]),
        (7, windows[:, :2]),
    ]:
        with pytest.raises(ValueError):
            loader.fill(*args[:i], bad, *args[i + 1 :])
    x.flags.writeable = False
    with pytest.raises(ValueError):
        loader.fill(*args)
    x.flags.writeable = True
    for key in ["labels", "offsets"]:
        valid = getattr(loader, key)
        setattr(loader, key, valid[:-1])
        with pytest.raises(ValueError):
            loader.fill(*args)
        setattr(loader, key, valid)
    try:
        # Invalid ranges must be rejected before dereferencing private pointers.
        for key, bad in [("labels", 20), ("offsets", len(loader.labels) + 1)]:
            valid = getattr(loader, key)
            invalid = valid.copy()
            invalid.flat[0] = bad
            setattr(loader, key, invalid)
            with pytest.raises(RuntimeError):
                loader.fill(*args)
            setattr(loader, key, valid)
        ids[2] = len(ds)
        with pytest.raises(RuntimeError):
            loader.fill(*args)
        ids[2] = 2
        windows[2, 0] = 0
        with pytest.raises(RuntimeError):
            loader.fill(*args)
        windows[2, 0] = 128
        loader.fill(*args)
    finally:
        loader.close()


def test_missing_library_and_abi(monkeypatch, tmp_path):
    monkeypatch.setenv("OI_LOADER_WORKERS", "1")
    with pytest.raises(FileNotFoundError):
        Loader(tmp_path / "missing.so", [])

    class WrongVersion:
        def oi20_loader_abi(self):
            return 0

    monkeypatch.setattr(ctypes, "CDLL", lambda _: WrongVersion())
    with pytest.raises(ValueError, match="ABI"):
        Loader(Path(__file__), [])
    for count in ("0", "17"):
        monkeypatch.setenv("OI_LOADER_WORKERS", count)
        with pytest.raises(ValueError, match="WORKERS"):
            Loader(Path(__file__), [])


@pytest.mark.skipif(
    os.getenv("OI_DETECTION_DATA") != "1", reason="requires cached OI-20"
)
def test_real_epoch_and_tails(library):
    ds = Dataset(
        "train",
        size=160,
        count=8192,
        augment=True,
        geometric=True,
        multiscale=True,
        assignment=True,
    )
    native = ds._loader
    assert native is not None
    order = np.random.default_rng([42, 1]).permutation(len(ds))
    try:
        for ix in [*np.array_split(order, 128), order[-17:], order[-1:]]:
            ds._loader = None
            reference = ds.batch(ix, 1)
            ds._loader = native
            assert_equal(ds.batch(ix, 1), reference)
    finally:
        native.close()
