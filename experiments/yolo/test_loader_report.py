"""CPU-only checks for loader comparison safeguards."""

import pytest

from loader_report import check_loader, check_parity


def test_loader_provenance():
    check_loader(dict(backend="numpy", workers=1), "numpy")
    valid = dict(
        backend="native", workers=4, source_sha256="a" * 64, binary_sha256="b" * 64
    )
    check_loader(valid, "native")
    for bad in (
        None,
        {},
        dict(valid, workers=True),
        dict(valid, workers=17),
        dict(valid, backend="numpy"),
        dict(valid, source_sha256=None),
        dict(valid, binary_sha256="abc"),
    ):
        with pytest.raises(ValueError):
            check_loader(bad, "native")


def test_training_parity():
    metrics = dict(
        losses=[3.0, 2.0], validation=[{"ap50": {"a": 0.2}}], best="one", final="two"
    )
    before = "same", "numpy", {"wall_s": 10}, metrics
    after = "same", "native", {"wall_s": 8}, metrics
    check_parity(before, after)
    with pytest.raises(ValueError):
        check_parity(before, ("other", *after[1:]))
    for field in metrics:
        with pytest.raises(ValueError, match=field):
            check_parity(before, (*after[:3], dict(metrics, **{field: None})))
